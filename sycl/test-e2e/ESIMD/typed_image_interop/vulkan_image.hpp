// Fills Vulkan images with Vulkan, imports their dedicated memory into Level
// Zero images through opaque Win32 handles, runs the kernels of
// typed_image_interop.hpp on them and checks the written image with Vulkan.

#include "typed_image_interop.hpp"

#include "../../bindless_images/vulkan_interop/sycl_vulkan_setup.hpp"

// In the order of formatNames, by channelIndex
static const VkFormat vkFormats[][3] = {
    {VK_FORMAT_R32_SFLOAT, VK_FORMAT_R32G32_SFLOAT,
     VK_FORMAT_R32G32B32A32_SFLOAT},
    {VK_FORMAT_R16_SFLOAT, VK_FORMAT_R16G16_SFLOAT,
     VK_FORMAT_R16G16B16A16_SFLOAT},
    {VK_FORMAT_R8_UNORM, VK_FORMAT_R8G8_UNORM, VK_FORMAT_R8G8B8A8_UNORM},
    {VK_FORMAT_R8_SNORM, VK_FORMAT_R8G8_SNORM, VK_FORMAT_R8G8B8A8_SNORM},
    {VK_FORMAT_R16_UNORM, VK_FORMAT_R16G16_UNORM, VK_FORMAT_R16G16B16A16_UNORM},
    {VK_FORMAT_R16_SNORM, VK_FORMAT_R16G16_SNORM, VK_FORMAT_R16G16B16A16_SNORM},
    {{}, {}, VK_FORMAT_A2B10G10R10_UNORM_PACK32}};

static void barrier(VkCommandBuffer cmd, VkImage image, VkImageLayout from,
                    VkImageLayout to,
                    uint32_t srcFamily = VK_QUEUE_FAMILY_IGNORED,
                    uint32_t dstFamily = VK_QUEUE_FAMILY_IGNORED) {
  VkImageMemoryBarrier b = createImageMemoryBarrier(
      image, /*mipLevels=*/1, from, to, VK_ACCESS_MEMORY_WRITE_BIT,
      VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
  b.srcQueueFamilyIndex = srcFamily;
  b.dstQueueFamilyIndex = dstFamily;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                       VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                       /*dependencyFlags=*/0,
                       /*memoryBarrierCount=*/0, /*pMemoryBarriers=*/nullptr,
                       /*bufferMemoryBarrierCount=*/0,
                       /*pBufferMemoryBarriers=*/nullptr,
                       /*imageMemoryBarrierCount=*/1, &b);
}

size_t runTest(const Options &o) {
  VulkanContext vk = createSyclVulkanContext();
  VulkanContextGuard vkGuard{vk};
  const VkFormat format = vkFormats[o.format->id][o.format->channelIndex()];
  if (!isExportableImageFormatSupported(
          vk, format, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL,
          VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
              VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
              VK_IMAGE_USAGE_TRANSFER_DST_BIT)) {
    std::cout << "Format not supported, skipping" << std::endl;
    return 0;
  }

  const VkExtent3D extent = {uint32_t(o.width), uint32_t(o.height), 1};
  const size_t rowPitch = o.width * o.format->pixelBytes();
  BufferResources staging = createStagingBuffer(
      vk, rowPitch * o.height,
      VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
  uint8_t *stagingData;
  VK_CHECK(vkMapMemory(vk.device, staging.memory, /*offset=*/0, VK_WHOLE_SIZE,
                       /*flags=*/0, reinterpret_cast<void **>(&stagingData)));
  VkBufferImageCopy region = {};
  region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  region.imageExtent = extent;
  // Records commands and waits for them
  auto execute = [&](auto record) {
    VkCommandPool pool;
    VkCommandBuffer cmd = createCommandBuffer(vk, pool);
    VkCommandBufferBeginInfo beginInfo = {
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VK_CHECK(vkBeginCommandBuffer(cmd, &beginInfo));
    record(cmd);
    submitCommandBuffer(vk, cmd, pool);
  };

  // Acquires an image from SYCL, copies between it and the staging buffer, and
  // releases it to SYCL in the GENERAL layout
  auto copy = [&](VkImage image, bool toImage) {
    execute([&](VkCommandBuffer cmd) {
      const VkImageLayout layout = toImage
                                       ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
                                       : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
      barrier(cmd, image, VK_IMAGE_LAYOUT_GENERAL, layout,
              VK_QUEUE_FAMILY_EXTERNAL, vk.queueFamilyIndex);
      if (toImage)
        vkCmdCopyBufferToImage(cmd, staging.buffer, image, layout,
                               /*regionCount=*/1, &region);
      else
        vkCmdCopyImageToBuffer(cmd, image, layout, staging.buffer,
                               /*regionCount=*/1, &region);
      barrier(cmd, image, layout, VK_IMAGE_LAYOUT_GENERAL, vk.queueFamilyIndex,
              VK_QUEUE_FAMILY_EXTERNAL);
    });
  };

  // Source, auxiliary and destination images, released to SYCL in the GENERAL
  // layout
  ImageResources images[3];
  for (int i = 0; i < 3; ++i) {
    images[i] = createExportableImage(vk, extent, format, VK_IMAGE_TYPE_2D);
    execute([&](VkCommandBuffer cmd) {
      barrier(cmd, images[i].image, VK_IMAGE_LAYOUT_UNDEFINED,
              VK_IMAGE_LAYOUT_GENERAL);
      barrier(cmd, images[i].image, VK_IMAGE_LAYOUT_GENERAL,
              VK_IMAGE_LAYOUT_GENERAL, vk.queueFamilyIndex,
              VK_QUEUE_FAMILY_EXTERNAL);
    });
  }
  auto fill = [&](uint32_t salt) {
    for (int i = 0; i < 2; ++i) {
      packPattern(o, salt + i, stagingData, rowPitch);
      copy(images[i].image, /*toImage=*/true);
    }
  };
  fill(/*salt=*/0);

  size_t errors;
  {
    sycl::queue q;
    std::unique_ptr<ZeTexture> textures[3];
    for (int i = 0; i < 3; ++i) {
      ze_external_memory_import_win32_handle_t importDesc{
          ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMPORT_WIN32};
      importDesc.flags = ZE_EXTERNAL_MEMORY_TYPE_FLAG_OPAQUE_WIN32;
      importDesc.handle = getMemHandle(vk, images[i].memory);
      textures[i] = std::make_unique<ZeTexture>(q, o, &importDesc);
      // The image doesn't need the handle after the import
      CloseHandle(importDesc.handle);
    }
    errors = readWriteAndCheck(q, o, *textures[0]->image, *textures[1]->image,
                               *textures[2]->image, fill, [&] {
                                 copy(images[2].image, /*toImage=*/false);
                                 return unpack(o, stagingData, rowPitch);
                               });
  }

  vkUnmapMemory(vk.device, staging.memory);
  cleanupBuffer(vk, staging);
  for (ImageResources &image : images)
    cleanupImageResources(vk, image);
  return errors;
}
