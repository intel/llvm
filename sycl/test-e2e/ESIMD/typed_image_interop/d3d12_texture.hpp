// Fills D3D12 textures with D3D12, imports them into Level Zero images through
// shared handles of the resources, or the names of the handles, runs the
// kernels of typed_image_interop.hpp on them and checks the written texture
// with D3D12.

#include "typed_image_interop.hpp"

#include "../../bindless_images/dx12_interop/d3d12_setup.hpp"

// In the order of formatNames, by channelIndex
static const DXGI_FORMAT dxgiFormats[][3] = {
    {DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32G32_FLOAT,
     DXGI_FORMAT_R32G32B32A32_FLOAT},
    {DXGI_FORMAT_R16_FLOAT, DXGI_FORMAT_R16G16_FLOAT,
     DXGI_FORMAT_R16G16B16A16_FLOAT},
    {DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_R8G8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM},
    {DXGI_FORMAT_R8_SNORM, DXGI_FORMAT_R8G8_SNORM, DXGI_FORMAT_R8G8B8A8_SNORM},
    {DXGI_FORMAT_R16_UNORM, DXGI_FORMAT_R16G16_UNORM,
     DXGI_FORMAT_R16G16B16A16_UNORM},
    {DXGI_FORMAT_R16_SNORM, DXGI_FORMAT_R16G16_SNORM,
     DXGI_FORMAT_R16G16B16A16_SNORM},
    {{}, {}, DXGI_FORMAT_R10G10B10A2_UNORM}};

static ComPtr<ID3D12Resource> createResource(D3D12Context &ctx,
                                             const D3D12_RESOURCE_DESC &desc,
                                             D3D12_HEAP_TYPE heapType,
                                             D3D12_HEAP_FLAGS heapFlags,
                                             D3D12_RESOURCE_STATES state) {
  const D3D12_HEAP_PROPERTIES heap = {heapType};
  ComPtr<ID3D12Resource> resource;
  ThrowIfFailed(ctx.device->CreateCommittedResource(
                    &heap, heapFlags, &desc, state,
                    /*pOptimizedClearValue=*/nullptr, IID_PPV_ARGS(&resource)),
                "CreateCommittedResource failed");
  return resource;
}

// Buffer for copies from and to the texture, and the footprint of the texture
static ComPtr<ID3D12Resource>
createCopyBuffer(D3D12Context &ctx, ID3D12Resource *texture,
                 D3D12_HEAP_TYPE heapType,
                 D3D12_PLACED_SUBRESOURCE_FOOTPRINT &footprint) {
  const D3D12_RESOURCE_DESC texDesc = texture->GetDesc();
  UINT64 size;
  ctx.device->GetCopyableFootprints(&texDesc, /*FirstSubresource=*/0,
                                    /*NumSubresources=*/1, /*BaseOffset=*/0,
                                    &footprint, /*pNumRows=*/nullptr,
                                    /*pRowSizeInBytes=*/nullptr, &size);
  D3D12_RESOURCE_DESC desc = {D3D12_RESOURCE_DIMENSION_BUFFER};
  desc.Width = size;
  desc.Height = desc.DepthOrArraySize = desc.MipLevels = 1;
  desc.SampleDesc.Count = 1;
  desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  return createResource(ctx, desc, heapType, D3D12_HEAP_FLAG_NONE,
                        heapType == D3D12_HEAP_TYPE_UPLOAD
                            ? D3D12_RESOURCE_STATE_GENERIC_READ
                            : D3D12_RESOURCE_STATE_COPY_DEST);
}

// Records a copy between the texture, which is in the state it's shared in,
// and the buffer
static void recordCopy(D3D12Context &ctx, ID3D12Resource *texture,
                       ID3D12Resource *buffer,
                       const D3D12_PLACED_SUBRESOURCE_FOOTPRINT &footprint,
                       D3D12_RESOURCE_STATES sharedState, bool toTexture) {
  D3D12_TEXTURE_COPY_LOCATION tex = {texture};
  tex.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
  D3D12_TEXTURE_COPY_LOCATION buf = {buffer};
  buf.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
  buf.PlacedFootprint = footprint;
  const D3D12_RESOURCE_STATES copyState =
      toTexture ? D3D12_RESOURCE_STATE_COPY_DEST
                : D3D12_RESOURCE_STATE_COPY_SOURCE;
  transitionResource(ctx, texture, sharedState, copyState);
  ctx.cmdList->CopyTextureRegion(
      toTexture ? &tex : &buf, /*DstX=*/0, /*DstY=*/0,
      /*DstZ=*/0, toTexture ? &buf : &tex, /*pSrcBox=*/nullptr);
  transitionResource(ctx, texture, copyState, sharedState);
}

size_t runTest(const Options &o) {
  const D3D12_RESOURCE_STATES readState =
      o.shaderStates ? D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
                     : D3D12_RESOURCE_STATE_COMMON;
  const D3D12_RESOURCE_STATES writeState =
      o.shaderStates ? D3D12_RESOURCE_STATE_UNORDERED_ACCESS
                     : D3D12_RESOURCE_STATE_COMMON;
  sycl::queue q;
  D3D12Context ctx = createD3D12Context(q.get_device());
  std::unique_ptr<void, BOOL (*)(HANDLE)> fenceEventGuard(ctx.fenceEvent,
                                                          CloseHandle);
  const DXGI_FORMAT format =
      dxgiFormats[o.format->id][o.format->channelIndex()];
  D3D12_FEATURE_DATA_FORMAT_SUPPORT support = {format};
  ThrowIfFailed(ctx.device->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT,
                                                &support, sizeof(support)),
                "CheckFeatureSupport failed");
  if (!(support.Support1 & D3D12_FORMAT_SUPPORT1_SHADER_LOAD) ||
      !(support.Support2 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE)) {
    std::cout << "Format not supported, skipping" << std::endl;
    return 0;
  }

  // Source, auxiliary and destination textures, committed on a shared heap in
  // the state they are shared in. Not ALLOW_SIMULTANEOUS_ACCESS, which disables
  // compression.
  ComPtr<ID3D12Resource> textures[3];
  for (int i = 0; i < 3; ++i) {
    D3D12_RESOURCE_DESC desc = {D3D12_RESOURCE_DIMENSION_TEXTURE2D};
    desc.Width = o.width;
    desc.Height = o.height;
    desc.DepthOrArraySize = desc.MipLevels = 1;
    desc.Format = format;
    desc.SampleDesc.Count = 1;
    desc.Flags = i == 2 ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
                        : D3D12_RESOURCE_FLAG_NONE;
    textures[i] =
        createResource(ctx, desc, D3D12_HEAP_TYPE_DEFAULT,
                       D3D12_HEAP_FLAG_SHARED, i == 2 ? writeState : readState);
  }
  auto fill = [&](uint32_t salt) {
    // Alive until the fill completed
    ComPtr<ID3D12Resource> uploadBuffers[2];
    ThrowIfFailed(ctx.cmdAlloc->Reset());
    ThrowIfFailed(
        ctx.cmdList->Reset(ctx.cmdAlloc.Get(), /*pInitialState=*/nullptr));
    for (int i = 0; i < 2; ++i) {
      D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint;
      uploadBuffers[i] = createCopyBuffer(ctx, textures[i].Get(),
                                          D3D12_HEAP_TYPE_UPLOAD, footprint);
      uint8_t *data;
      ThrowIfFailed(uploadBuffers[i]->Map(/*Subresource=*/0,
                                          /*pReadRange=*/nullptr,
                                          reinterpret_cast<void **>(&data)));
      packPattern(o, salt + i, data + footprint.Offset,
                  footprint.Footprint.RowPitch);
      uploadBuffers[i]->Unmap(/*Subresource=*/0, /*pWrittenRange=*/nullptr);
      recordCopy(ctx, textures[i].Get(), uploadBuffers[i].Get(), footprint,
                 readState, /*toTexture=*/true);
    }
    ThrowIfFailed(ctx.cmdList->Close());
    executeAndWait(ctx);
  };
  fill(/*salt=*/0);

  std::unique_ptr<ZeTexture> zeTextures[3];
  for (int i = 0; i < 3; ++i) {
    // Imported by handle or by name. The image doesn't need the handle, which
    // keeps the name, after the import.
    const std::wstring name = L"Global\\SYCLTypedImage" +
                              std::to_wstring(GetCurrentProcessId()) + L"_" +
                              std::to_wstring(i);
    HANDLE handle;
    ThrowIfFailed(ctx.device->CreateSharedHandle(
                      textures[i].Get(), /*pAttributes=*/nullptr, GENERIC_ALL,
                      o.named ? name.c_str() : nullptr, &handle),
                  "CreateSharedHandle failed");
    ze_external_memory_import_win32_handle_t importDesc{
        ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMPORT_WIN32};
    importDesc.flags = ZE_EXTERNAL_MEMORY_TYPE_FLAG_D3D12_RESOURCE;
    importDesc.handle = o.named ? nullptr : handle;
    importDesc.name = o.named ? name.c_str() : nullptr;
    zeTextures[i] = std::make_unique<ZeTexture>(q, o, &importDesc);
    CloseHandle(handle);
  }

  return readWriteAndCheck(
      q, o, *zeTextures[0]->image, *zeTextures[1]->image, *zeTextures[2]->image,
      fill, [&] {
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint;
        ComPtr<ID3D12Resource> buffer = createCopyBuffer(
            ctx, textures[2].Get(), D3D12_HEAP_TYPE_READBACK, footprint);
        ThrowIfFailed(ctx.cmdAlloc->Reset());
        ThrowIfFailed(
            ctx.cmdList->Reset(ctx.cmdAlloc.Get(), /*pInitialState=*/nullptr));
        recordCopy(ctx, textures[2].Get(), buffer.Get(), footprint, writeState,
                   /*toTexture=*/false);
        ThrowIfFailed(ctx.cmdList->Close());
        executeAndWait(ctx);
        uint8_t *data;
        ThrowIfFailed(buffer->Map(/*Subresource=*/0, /*pReadRange=*/nullptr,
                                  reinterpret_cast<void **>(&data)));
        std::vector<uint32_t> raw =
            unpack(o, data + footprint.Offset, footprint.Footprint.RowPitch);
        buffer->Unmap(/*Subresource=*/0, /*pWrittenRange=*/nullptr);
        return raw;
      });
}
