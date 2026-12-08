//===--------- image.cpp - Level Zero Adapter -----------------------------===//
//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <loader/ze_loader.h>

#include "device.hpp"
#include "helpers/memory_helpers.hpp"
#include "image_common.hpp"
#include "interfaces.hpp"
#include "logger/ur_logger.hpp"
#include "platform.hpp"
#include "sampler.hpp"

#include <string>

#ifdef _WIN32
#include <windows.h>
#endif

namespace ur::level_zero {
namespace {

#ifdef _WIN32
// SYCL/UR carry NT object names as wide strings (LPCWSTR); L0's
// ze_external_semaphore_win32_ext_desc_t::name is char* interpreted as UTF-8
// by NEO. Convert at the adapter boundary. Returns empty on an empty or
// invalid UTF-16 name.
std::string wideToUtf8(const wchar_t *wideName) {
  int len = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, wideName, -1,
                                nullptr, 0, nullptr, nullptr);
  if (len <= 1) {
    return {};
  }
  std::string utf8(static_cast<size_t>(len), '\0');
  if (WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, wideName, -1,
                          utf8.data(), len, nullptr, nullptr) != len) {
    return {};
  }
  utf8.pop_back();
  return utf8;
}
#endif

/// Construct UR image format from ZE image desc.
ur_result_t ze2urImageFormat(const ze_image_format_t &ZeImageFormat,
                             ur_image_format_t *UrImageFormat) {
  size_t ZeImageFormatTypeSize;
  switch (ZeImageFormat.layout) {
  case ZE_IMAGE_FORMAT_LAYOUT_8:
  case ZE_IMAGE_FORMAT_LAYOUT_8_8:
  case ZE_IMAGE_FORMAT_LAYOUT_8_8_8:
  case ZE_IMAGE_FORMAT_LAYOUT_8_8_8_8:
    ZeImageFormatTypeSize = 8;
    break;
  case ZE_IMAGE_FORMAT_LAYOUT_16:
  case ZE_IMAGE_FORMAT_LAYOUT_16_16:
  case ZE_IMAGE_FORMAT_LAYOUT_16_16_16:
  case ZE_IMAGE_FORMAT_LAYOUT_16_16_16_16:
    ZeImageFormatTypeSize = 16;
    break;
  case ZE_IMAGE_FORMAT_LAYOUT_32:
  case ZE_IMAGE_FORMAT_LAYOUT_32_32:
  case ZE_IMAGE_FORMAT_LAYOUT_32_32_32:
  case ZE_IMAGE_FORMAT_LAYOUT_32_32_32_32:
    ZeImageFormatTypeSize = 32;
    break;
  default:
    UR_LOG(ERR,
           "ze2urImageFormat: unsupported image format layout: layout = {}",
           ZeImageFormat.layout);
    return UR_RESULT_ERROR_INVALID_VALUE;
  }

  ur_image_channel_order_t ChannelOrder;
  switch (ZeImageFormat.layout) {
  case ZE_IMAGE_FORMAT_LAYOUT_8:
  case ZE_IMAGE_FORMAT_LAYOUT_16:
  case ZE_IMAGE_FORMAT_LAYOUT_32:
    switch (ZeImageFormat.x) {
    case ZE_IMAGE_FORMAT_SWIZZLE_R:
      ChannelOrder = UR_IMAGE_CHANNEL_ORDER_R;
      break;
    case ZE_IMAGE_FORMAT_SWIZZLE_A:
      ChannelOrder = UR_IMAGE_CHANNEL_ORDER_A;
      break;
    default:
      UR_LOG(ERR, "ze2urImageFormat: unexpected image format channel x: x = {}",
             ZeImageFormat.x);
      return UR_RESULT_ERROR_INVALID_VALUE;
    }
    break;
  case ZE_IMAGE_FORMAT_LAYOUT_8_8:
  case ZE_IMAGE_FORMAT_LAYOUT_16_16:
  case ZE_IMAGE_FORMAT_LAYOUT_32_32:
    if (ZeImageFormat.x != ZE_IMAGE_FORMAT_SWIZZLE_R) {
      UR_LOG(ERR, "ze2urImageFormat: unexpected image format channel x: x = {}",
             ZeImageFormat.x);
      return UR_RESULT_ERROR_INVALID_VALUE;
    }
    switch (ZeImageFormat.y) {
    case ZE_IMAGE_FORMAT_SWIZZLE_G:
      ChannelOrder = UR_IMAGE_CHANNEL_ORDER_RG;
      break;
    case ZE_IMAGE_FORMAT_SWIZZLE_A:
      ChannelOrder = UR_IMAGE_CHANNEL_ORDER_RA;
      break;
    case ZE_IMAGE_FORMAT_SWIZZLE_X:
      ChannelOrder = UR_IMAGE_CHANNEL_ORDER_RX;
      break;
    default:
      UR_LOG(ERR,
             "ze2urImageFormat: unexpected image format channel y: y = {}\n",
             ZeImageFormat.y);
      return UR_RESULT_ERROR_INVALID_VALUE;
    }
    break;
  case ZE_IMAGE_FORMAT_LAYOUT_8_8_8:
  case ZE_IMAGE_FORMAT_LAYOUT_16_16_16:
  case ZE_IMAGE_FORMAT_LAYOUT_32_32_32:
    if (ZeImageFormat.x == ZE_IMAGE_FORMAT_SWIZZLE_R &&
        ZeImageFormat.y == ZE_IMAGE_FORMAT_SWIZZLE_G) {
      switch (ZeImageFormat.z) {
      case ZE_IMAGE_FORMAT_SWIZZLE_B:
        ChannelOrder = UR_IMAGE_CHANNEL_ORDER_RGB;
        break;
      case ZE_IMAGE_FORMAT_SWIZZLE_X:
        ChannelOrder = UR_IMAGE_CHANNEL_ORDER_RGX;
        break;
      default:
        UR_LOG(ERR,
               "ze2urImageFormat: unexpected image format channel z: z = {}\n",
               ZeImageFormat.z);
        return UR_RESULT_ERROR_INVALID_VALUE;
      }
    } else {
      UR_LOG(ERR, "ze2urImageFormat: unexpected image format channel");
      return UR_RESULT_ERROR_INVALID_VALUE;
    }
    break;
  case ZE_IMAGE_FORMAT_LAYOUT_8_8_8_8:
  case ZE_IMAGE_FORMAT_LAYOUT_16_16_16_16:
  case ZE_IMAGE_FORMAT_LAYOUT_32_32_32_32:
    if (ZeImageFormat.x == ZE_IMAGE_FORMAT_SWIZZLE_R &&
        ZeImageFormat.y == ZE_IMAGE_FORMAT_SWIZZLE_G &&
        ZeImageFormat.z == ZE_IMAGE_FORMAT_SWIZZLE_B) {
      switch (ZeImageFormat.w) {
      case ZE_IMAGE_FORMAT_SWIZZLE_X:
        ChannelOrder = UR_IMAGE_CHANNEL_ORDER_RGBX;
        break;
      case ZE_IMAGE_FORMAT_SWIZZLE_A:
        ChannelOrder = UR_IMAGE_CHANNEL_ORDER_RGBA;
        break;
      default:
        UR_LOG(ERR,
               "ze2urImageFormat: unexpected image format channel w: w "
               "= {}",
               ZeImageFormat.x);
        return UR_RESULT_ERROR_INVALID_VALUE;
      }
    } else if (ZeImageFormat.x == ZE_IMAGE_FORMAT_SWIZZLE_A &&
               ZeImageFormat.y == ZE_IMAGE_FORMAT_SWIZZLE_R &&
               ZeImageFormat.z == ZE_IMAGE_FORMAT_SWIZZLE_G &&
               ZeImageFormat.w == ZE_IMAGE_FORMAT_SWIZZLE_B) {
      ChannelOrder = UR_IMAGE_CHANNEL_ORDER_ARGB;
    } else if (ZeImageFormat.x == ZE_IMAGE_FORMAT_SWIZZLE_B &&
               ZeImageFormat.y == ZE_IMAGE_FORMAT_SWIZZLE_G &&
               ZeImageFormat.z == ZE_IMAGE_FORMAT_SWIZZLE_R &&
               ZeImageFormat.w == ZE_IMAGE_FORMAT_SWIZZLE_A) {
      ChannelOrder = UR_IMAGE_CHANNEL_ORDER_BGRA;
    } else {
      UR_LOG(ERR, "ze2urImageFormat: unexpected image format channel");
      return UR_RESULT_ERROR_INVALID_VALUE;
    }
    break;
  default:
    UR_LOG(ERR,
           "ze2urImageFormat: unsupported image format layout: layout = {}",
           ZeImageFormat.layout);
    return UR_RESULT_ERROR_INVALID_VALUE;
  }

  ur_image_channel_type_t ChannelType;
  switch (ZeImageFormat.type) {
  case ZE_IMAGE_FORMAT_TYPE_UINT:
    if (ZeImageFormatTypeSize == 8) {
      ChannelType = UR_IMAGE_CHANNEL_TYPE_UNSIGNED_INT8;
    } else if (ZeImageFormatTypeSize == 16) {
      ChannelType = UR_IMAGE_CHANNEL_TYPE_UNSIGNED_INT16;
    } else if (ZeImageFormatTypeSize == 32) {
      ChannelType = UR_IMAGE_CHANNEL_TYPE_UNSIGNED_INT32;
    } else {
      UR_LOG(
          ERR,
          "ze2urImageFormat: unexpected image format type size for UINT: size "
          "= {}",
          ZeImageFormatTypeSize);
      return UR_RESULT_ERROR_INVALID_VALUE;
    }
    break;
  case ZE_IMAGE_FORMAT_TYPE_SINT:
    if (ZeImageFormatTypeSize == 8) {
      ChannelType = UR_IMAGE_CHANNEL_TYPE_SIGNED_INT8;
    } else if (ZeImageFormatTypeSize == 16) {
      ChannelType = UR_IMAGE_CHANNEL_TYPE_SIGNED_INT16;
    } else if (ZeImageFormatTypeSize == 32) {
      ChannelType = UR_IMAGE_CHANNEL_TYPE_SIGNED_INT32;
    } else {
      UR_LOG(
          ERR,
          "ze2urImageFormat: unexpected image format type size for SINT: size "
          "= {}",
          ZeImageFormatTypeSize);
      return UR_RESULT_ERROR_INVALID_VALUE;
    }
    break;
  case ZE_IMAGE_FORMAT_TYPE_UNORM:
    switch (ZeImageFormatTypeSize) {
    case 8:
      ChannelType = UR_IMAGE_CHANNEL_TYPE_UNORM_INT8;
      break;
    case 16:
      ChannelType = UR_IMAGE_CHANNEL_TYPE_UNORM_INT16;
      break;
    default:
      UR_LOG(ERR,
             "ze2urImageFormat: unexpected image format type size: size "
             "= {}",
             ZeImageFormatTypeSize);
      return UR_RESULT_ERROR_INVALID_VALUE;
    }
    break;
  case ZE_IMAGE_FORMAT_TYPE_SNORM:
    switch (ZeImageFormatTypeSize) {
    case 8:
      ChannelType = UR_IMAGE_CHANNEL_TYPE_SNORM_INT8;
      break;
    case 16:
      ChannelType = UR_IMAGE_CHANNEL_TYPE_SNORM_INT16;
      break;
    default:
      UR_LOG(ERR,
             "ze2urImageFormat: unexpected image format type size: size "
             "= {}",
             ZeImageFormatTypeSize);
      return UR_RESULT_ERROR_INVALID_VALUE;
    }
    break;
  case ZE_IMAGE_FORMAT_TYPE_FLOAT:
    switch (ZeImageFormatTypeSize) {
    case 16:
      ChannelType = UR_IMAGE_CHANNEL_TYPE_HALF_FLOAT;
      break;
    case 32:
      ChannelType = UR_IMAGE_CHANNEL_TYPE_FLOAT;
      break;
    default:
      UR_LOG(ERR,
             "ze2urImageFormat: unexpected image format type size: size "
             "= {}",
             ZeImageFormatTypeSize);
      return UR_RESULT_ERROR_INVALID_VALUE;
    }
    break;
  default:
    UR_LOG(ERR, "ze2urImageFormat: unsupported image format type: type = {}",
           ZeImageFormat.type);
    return UR_RESULT_ERROR_INVALID_VALUE;
  }

  UrImageFormat->channelOrder = ChannelOrder;
  UrImageFormat->channelType = ChannelType;
  return UR_RESULT_SUCCESS;
}

/// Construct UR bindless image struct from ZE image handle and desc.
ur_result_t createUrImgFromZeImage(ze_context_handle_t hContext,
                                   ze_device_handle_t hDevice,
                                   const ZeStruct<ze_image_desc_t> &ZeImageDesc,
                                   ur_exp_image_mem_native_handle_t *pImg) {
  v2::raii::ze_image_handle_t ZeImage;
  try {
    ZE2UR_CALL_THROWS(zeImageCreate,
                      (hContext, hDevice, &ZeImageDesc, ZeImage.ptr()));
    ZE2UR_CALL_THROWS(zeContextMakeImageResident,
                      (hContext, hDevice, ZeImage.get()));
  } catch (...) {
    return exceptionToResult(std::current_exception());
  }

  try {
    ur_bindless_mem_handle_t *urImg =
        new ur_bindless_mem_handle_t(ZeImage.get(), ZeImageDesc);
    ZeImage.release();
    *pImg = reinterpret_cast<ur_exp_image_mem_native_handle_t>(urImg);
  } catch (...) {
    return exceptionToResult(std::current_exception());
  }
  return UR_RESULT_SUCCESS;
}

// Chain an sRGB descriptor directly after ZeImageDesc if the format is
// SRGBA. Every path that builds a ze_image_desc_t must call this, otherwise
// the image silently reads sRGB-encoded values. Srgb must outlive ZeImageDesc.
static void chainSrgbIfNeeded(const ur_image_format_t *pImageFormat,
                              ZeStruct<ze_srgb_ext_desc_t> &Srgb,
                              ze_image_desc_t &ZeImageDesc) {
  if (pImageFormat->channelOrder != UR_IMAGE_CHANNEL_ORDER_SRGBA)
    return;
  Srgb.sRGB = true;
  Srgb.pNext = ZeImageDesc.pNext;
  ZeImageDesc.pNext = &Srgb;
}

ur_result_t bindlessImagesCreateImpl(ur_context_handle_t hContext,
                                     ur_device_handle_t hDevice,
                                     ur_exp_image_mem_native_handle_t hImageMem,
                                     const ur_image_format_t *pImageFormat,
                                     const ur_image_desc_t *pImageDesc,
                                     const ur_sampler_desc_t *pSamplerDesc,
                                     ur_exp_image_native_handle_t *phImage) {
  UR_ASSERT(hContext && hDevice && hImageMem,
            UR_RESULT_ERROR_INVALID_NULL_HANDLE);
  UR_ASSERT(pImageFormat && pImageDesc && phImage,
            UR_RESULT_ERROR_INVALID_NULL_POINTER);

  ZeStruct<ze_image_desc_t> ZeImageDesc;
  UR_CALL(ur2zeImageDesc(pImageFormat, pImageDesc, ZeImageDesc));

  ZeStruct<ze_image_bindless_exp_desc_t> BindlessDesc;
  BindlessDesc.flags = ZE_IMAGE_BINDLESS_EXP_FLAG_BINDLESS;
  ZeImageDesc.pNext = &BindlessDesc;
  ZeStruct<ze_srgb_ext_desc_t> ZeSrgbDesc;
  chainSrgbIfNeeded(pImageFormat, ZeSrgbDesc, ZeImageDesc);

  ZeStruct<ze_sampler_desc_t> ZeSamplerDesc;
  const bool Sampled = (pSamplerDesc != nullptr);
  if (Sampled) {
    ze_api_version_t ZeApiVersion =
        common_cast(hContext)->getPlatform()->ZeApiVersion;
    UR_CALL(ur::level_zero::ur2zeSamplerDesc(ZeApiVersion, pSamplerDesc,
                                             ZeSamplerDesc));
    BindlessDesc.pNext = &ZeSamplerDesc;
    BindlessDesc.flags |= ZE_IMAGE_BINDLESS_EXP_FLAG_SAMPLED_IMAGE;
  }

  v2::raii::ze_image_handle_t ZeImage;

  ze_memory_allocation_properties_t MemAllocProperties{
      ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES, nullptr,
      ZE_MEMORY_TYPE_UNKNOWN, 0, 0};

  ze_context_handle_t zeCtx = common_cast(hContext)->getZeHandle();

  ZE2UR_CALL(zeMemGetAllocProperties,
             (zeCtx, reinterpret_cast<const void *>(hImageMem),
              &MemAllocProperties, nullptr));
  if (MemAllocProperties.type == ZE_MEMORY_TYPE_UNKNOWN) {
    ur_bindless_mem_handle_t *urImg =
        reinterpret_cast<ur_bindless_mem_handle_t *>(hImageMem);
    ze_image_handle_t zeImg1 = urImg->getZeImage();

    try {
      ZE2UR_CALL_THROWS(
          zeImageViewCreateExt,
          (zeCtx, hDevice->ZeDevice, &ZeImageDesc, zeImg1, ZeImage.ptr()));
      ZE2UR_CALL_THROWS(zeContextMakeImageResident,
                        (zeCtx, hDevice->ZeDevice, ZeImage.get()));
    } catch (...) {
      return exceptionToResult(std::current_exception());
    }
  } else if (MemAllocProperties.type == ZE_MEMORY_TYPE_DEVICE ||
             MemAllocProperties.type == ZE_MEMORY_TYPE_HOST ||
             MemAllocProperties.type == ZE_MEMORY_TYPE_SHARED) {
    ZeStruct<ze_image_pitched_exp_desc_t> PitchedDesc;
    PitchedDesc.ptr = reinterpret_cast<void *>(hImageMem);
    if (Sampled) {
      ZeSamplerDesc.pNext = &PitchedDesc;
    } else {
      BindlessDesc.pNext = &PitchedDesc;
    }

    // Only chain a ze_custom_pitch_exp_desc_t when SYCL has signalled a
    // user-declared pitch via ur_exp_image_user_pitch_desc_t on the pNext
    // chain. A non-zero pImageDesc->rowPitch alone is ambiguous: it may be
    // a driver-computed pitch (e.g. from urUSMPitchedAllocExp) bookkept back
    // through the descriptor, in which case letting L0 compute the pitch
    // itself is what we want.
    ZeStruct<ze_custom_pitch_exp_desc_t> CustomPitchDesc;
    if (const auto *UserPitch =
            find_stype_node<ur_exp_image_user_pitch_desc_t>(pImageDesc)) {
      CustomPitchDesc.rowPitch = UserPitch->rowPitch;
      CustomPitchDesc.slicePitch = UserPitch->slicePitch;
      PitchedDesc.pNext = &CustomPitchDesc;
    }

    try {
      ZE2UR_CALL_THROWS(zeImageCreate, (zeCtx, hDevice->ZeDevice, &ZeImageDesc,
                                        ZeImage.ptr()));
      ZE2UR_CALL_THROWS(zeContextMakeImageResident,
                        (zeCtx, hDevice->ZeDevice, ZeImage.get()));
    } catch (...) {
      return exceptionToResult(std::current_exception());
    }
  } else {
    return UR_RESULT_ERROR_INVALID_VALUE;
  }

  if (!hDevice->Platform->ZeImageGetDeviceOffsetExt.Supported)
    return UR_RESULT_ERROR_INVALID_OPERATION;

  uint64_t DeviceOffset{};
  ze_image_handle_t ZeImageTranslated;
  ZE2UR_CALL(zelLoaderTranslateHandle,
             (ZEL_HANDLE_IMAGE, ZeImage.get(), (void **)&ZeImageTranslated));
  ZE2UR_CALL(
      hDevice->Platform->ZeImageGetDeviceOffsetExt.zeImageGetDeviceOffsetExp,
      (ZeImageTranslated, &DeviceOffset));
  *phImage = DeviceOffset;

  // Exclusive lock: the map below is mutated; unlock() (not release()) is
  // required so the device mutex is actually released afterwards.
  std::unique_lock<ur_shared_mutex> Lock(hDevice->Mutex);
  hDevice->ZeOffsetToImageHandleMap[*phImage] = ZeImage.get();
  Lock.unlock();
  ZeImage.release();

  return UR_RESULT_SUCCESS;
}

/// Return element size in bytes of a pixel.
uint32_t getPixelSizeBytes(const ur_image_format_t *Format) {
  uint32_t NumChannels = 0;
  switch (Format->channelOrder) {
  case UR_IMAGE_CHANNEL_ORDER_A:
  case UR_IMAGE_CHANNEL_ORDER_R:
  case UR_IMAGE_CHANNEL_ORDER_INTENSITY:
  case UR_IMAGE_CHANNEL_ORDER_LUMINANCE:
  case UR_IMAGE_CHANNEL_ORDER_FORCE_UINT32:
    NumChannels = 1;
    break;
  case UR_IMAGE_CHANNEL_ORDER_RG:
  case UR_IMAGE_CHANNEL_ORDER_RA:
  case UR_IMAGE_CHANNEL_ORDER_RX:
    NumChannels = 2;
    break;
  case UR_IMAGE_CHANNEL_ORDER_RGB:
  case UR_IMAGE_CHANNEL_ORDER_RGX:
    NumChannels = 3;
    break;
  case UR_IMAGE_CHANNEL_ORDER_RGBA:
  case UR_IMAGE_CHANNEL_ORDER_BGRA:
  case UR_IMAGE_CHANNEL_ORDER_ARGB:
  case UR_IMAGE_CHANNEL_ORDER_ABGR:
  case UR_IMAGE_CHANNEL_ORDER_RGBX:
  case UR_IMAGE_CHANNEL_ORDER_SRGBA:
    NumChannels = 4;
    break;
  default:
    ur::unreachable();
  }
  uint32_t ChannelTypeSizeInBytes = 0;
  switch (Format->channelType) {
  case UR_IMAGE_CHANNEL_TYPE_SNORM_INT8:
  case UR_IMAGE_CHANNEL_TYPE_UNORM_INT8:
  case UR_IMAGE_CHANNEL_TYPE_SIGNED_INT8:
  case UR_IMAGE_CHANNEL_TYPE_UNSIGNED_INT8:
    ChannelTypeSizeInBytes = 1;
    break;
  case UR_IMAGE_CHANNEL_TYPE_SNORM_INT16:
  case UR_IMAGE_CHANNEL_TYPE_UNORM_INT16:
  case UR_IMAGE_CHANNEL_TYPE_SIGNED_INT16:
  case UR_IMAGE_CHANNEL_TYPE_UNSIGNED_INT16:
  case UR_IMAGE_CHANNEL_TYPE_UNORM_SHORT_565:
  case UR_IMAGE_CHANNEL_TYPE_UNORM_SHORT_555:
  case UR_IMAGE_CHANNEL_TYPE_HALF_FLOAT:
    ChannelTypeSizeInBytes = 2;
    break;
  case UR_IMAGE_CHANNEL_TYPE_INT_101010:
  case UR_IMAGE_CHANNEL_TYPE_SIGNED_INT32:
  case UR_IMAGE_CHANNEL_TYPE_UNSIGNED_INT32:
  case UR_IMAGE_CHANNEL_TYPE_FLOAT:
  case UR_IMAGE_CHANNEL_TYPE_FORCE_UINT32:
    ChannelTypeSizeInBytes = 4;
    break;
  default:
    ur::unreachable();
  }
  return NumChannels * ChannelTypeSizeInBytes;
}

std::pair<ze_image_format_type_t, size_t>
getImageFormatTypeAndSize(const ur_image_format_t *ImageFormat) {
  ze_image_format_type_t ZeImageFormatType;
  size_t ZeImageFormatTypeSize;
  switch (ImageFormat->channelType) {
  case UR_IMAGE_CHANNEL_TYPE_FLOAT: {
    ZeImageFormatType = ZE_IMAGE_FORMAT_TYPE_FLOAT;
    ZeImageFormatTypeSize = 32;
    break;
  }
  case UR_IMAGE_CHANNEL_TYPE_HALF_FLOAT: {
    ZeImageFormatType = ZE_IMAGE_FORMAT_TYPE_FLOAT;
    ZeImageFormatTypeSize = 16;
    break;
  }
  case UR_IMAGE_CHANNEL_TYPE_UNSIGNED_INT32: {
    ZeImageFormatType = ZE_IMAGE_FORMAT_TYPE_UINT;
    ZeImageFormatTypeSize = 32;
    break;
  }
  case UR_IMAGE_CHANNEL_TYPE_UNSIGNED_INT16: {
    ZeImageFormatType = ZE_IMAGE_FORMAT_TYPE_UINT;
    ZeImageFormatTypeSize = 16;
    break;
  }
  case UR_IMAGE_CHANNEL_TYPE_UNSIGNED_INT8: {
    ZeImageFormatType = ZE_IMAGE_FORMAT_TYPE_UINT;
    ZeImageFormatTypeSize = 8;
    break;
  }
  case UR_IMAGE_CHANNEL_TYPE_UNORM_INT16: {
    ZeImageFormatType = ZE_IMAGE_FORMAT_TYPE_UNORM;
    ZeImageFormatTypeSize = 16;
    break;
  }
  case UR_IMAGE_CHANNEL_TYPE_UNORM_INT8: {
    ZeImageFormatType = ZE_IMAGE_FORMAT_TYPE_UNORM;
    ZeImageFormatTypeSize = 8;
    break;
  }
  case UR_IMAGE_CHANNEL_TYPE_SIGNED_INT32: {
    ZeImageFormatType = ZE_IMAGE_FORMAT_TYPE_SINT;
    ZeImageFormatTypeSize = 32;
    break;
  }
  case UR_IMAGE_CHANNEL_TYPE_SIGNED_INT16: {
    ZeImageFormatType = ZE_IMAGE_FORMAT_TYPE_SINT;
    ZeImageFormatTypeSize = 16;
    break;
  }
  case UR_IMAGE_CHANNEL_TYPE_SIGNED_INT8: {
    ZeImageFormatType = ZE_IMAGE_FORMAT_TYPE_SINT;
    ZeImageFormatTypeSize = 8;
    break;
  }
  case UR_IMAGE_CHANNEL_TYPE_SNORM_INT16: {
    ZeImageFormatType = ZE_IMAGE_FORMAT_TYPE_SNORM;
    ZeImageFormatTypeSize = 16;
    break;
  }
  case UR_IMAGE_CHANNEL_TYPE_SNORM_INT8: {
    ZeImageFormatType = ZE_IMAGE_FORMAT_TYPE_SNORM;
    ZeImageFormatTypeSize = 8;
    break;
  }
  default:
    UR_LOG(ERR, "ur2zeImageDesc: unsupported image data type: data type = {}",
           ImageFormat->channelType);
    ZeImageFormatType = ZE_IMAGE_FORMAT_TYPE_FORCE_UINT32;
    ZeImageFormatTypeSize = 0;
  }
  return {ZeImageFormatType, ZeImageFormatTypeSize};
}

} // namespace

bool is3ChannelOrder(ur_image_channel_order_t ChannelOrder) {
  switch (ChannelOrder) {
  case UR_IMAGE_CHANNEL_ORDER_RGB:
  case UR_IMAGE_CHANNEL_ORDER_RGX:
    return true;
  default:
    return false;
  }
}

/// Construct ZE image desc from UR image format and desc.
ur_result_t ur2zeImageDesc(const ur_image_format_t *ImageFormat,
                           const ur_image_desc_t *ImageDesc,
                           ZeStruct<ze_image_desc_t> &ZeImageDesc) {

  auto [ZeImageFormatType, ZeImageFormatTypeSize] =
      getImageFormatTypeAndSize(ImageFormat);

  if (ZeImageFormatTypeSize == 0) {
    return UR_RESULT_ERROR_UNSUPPORTED_IMAGE_FORMAT;
  }

  // The Level Zero sRGB decode extension is only defined for 8-bit unorm,
  // 4-channel images.
  if (ImageFormat->channelOrder == UR_IMAGE_CHANNEL_ORDER_SRGBA &&
      (ZeImageFormatType != ZE_IMAGE_FORMAT_TYPE_UNORM ||
       ZeImageFormatTypeSize != 8)) {
    UR_LOG(ERR, "ur2zeImageDesc: SRGBA channel order requires an 8-bit unorm "
                "channel type");
    return UR_RESULT_ERROR_UNSUPPORTED_IMAGE_FORMAT;
  }

  // TODO: populate the layout mapping
  ze_image_format_layout_t ZeImageFormatLayout;
  switch (ImageFormat->channelOrder) {
  case UR_IMAGE_CHANNEL_ORDER_R:
  case UR_IMAGE_CHANNEL_ORDER_A: {
    switch (ZeImageFormatTypeSize) {
    case 8:
      ZeImageFormatLayout = ZE_IMAGE_FORMAT_LAYOUT_8;
      break;
    case 16:
      ZeImageFormatLayout = ZE_IMAGE_FORMAT_LAYOUT_16;
      break;
    case 32:
      ZeImageFormatLayout = ZE_IMAGE_FORMAT_LAYOUT_32;
      break;
    default:
      UR_LOG(ERR, "ur2zeImageDesc: unexpected data type Size\n");
      return UR_RESULT_ERROR_UNSUPPORTED_IMAGE_FORMAT;
    }
    break;
  }
  case UR_IMAGE_CHANNEL_ORDER_RG:
  case UR_IMAGE_CHANNEL_ORDER_RA:
  case UR_IMAGE_CHANNEL_ORDER_RX: {
    switch (ZeImageFormatTypeSize) {
    case 8:
      ZeImageFormatLayout = ZE_IMAGE_FORMAT_LAYOUT_8_8;
      break;
    case 16:
      ZeImageFormatLayout = ZE_IMAGE_FORMAT_LAYOUT_16_16;
      break;
    case 32:
      ZeImageFormatLayout = ZE_IMAGE_FORMAT_LAYOUT_32_32;
      break;
    default:
      UR_LOG(ERR, "ur2zeImageDesc: unexpected data type Size\n");
      return UR_RESULT_ERROR_UNSUPPORTED_IMAGE_FORMAT;
    }
    break;
  }
  case UR_IMAGE_CHANNEL_ORDER_RGB:
  case UR_IMAGE_CHANNEL_ORDER_RGX: {
    switch (ZeImageFormatTypeSize) {
    case 8:
      ZeImageFormatLayout = ZE_IMAGE_FORMAT_LAYOUT_8_8_8;
      break;
    case 16:
      ZeImageFormatLayout = ZE_IMAGE_FORMAT_LAYOUT_16_16_16;
      break;
    case 32:
      ZeImageFormatLayout = ZE_IMAGE_FORMAT_LAYOUT_32_32_32;
      break;
    default:
      UR_LOG(ERR, "ur2zeImageDesc: unexpected data type size");
      return UR_RESULT_ERROR_UNSUPPORTED_IMAGE_FORMAT;
    }
    break;
  }
  case UR_IMAGE_CHANNEL_ORDER_RGBA:
  case UR_IMAGE_CHANNEL_ORDER_RGBX:
  case UR_IMAGE_CHANNEL_ORDER_BGRA:
  case UR_IMAGE_CHANNEL_ORDER_ARGB:
  case UR_IMAGE_CHANNEL_ORDER_ABGR:
  case UR_IMAGE_CHANNEL_ORDER_SRGBA: {
    switch (ZeImageFormatTypeSize) {
    case 8:
      ZeImageFormatLayout = ZE_IMAGE_FORMAT_LAYOUT_8_8_8_8;
      break;
    case 16:
      ZeImageFormatLayout = ZE_IMAGE_FORMAT_LAYOUT_16_16_16_16;
      break;
    case 32:
      ZeImageFormatLayout = ZE_IMAGE_FORMAT_LAYOUT_32_32_32_32;
      break;
    default:
      UR_LOG(ERR, "ur2zeImageDesc: unexpected data type Size\n");
      return UR_RESULT_ERROR_UNSUPPORTED_IMAGE_FORMAT;
    }
    break;
  }
  default:
    UR_LOG(ERR, "format layout = {}", ImageFormat->channelOrder);
    return UR_RESULT_ERROR_UNSUPPORTED_IMAGE_FORMAT;
    break;
  }

  ze_image_format_t ZeFormatDesc;
  switch (ImageFormat->channelOrder) {
  case UR_IMAGE_CHANNEL_ORDER_R:
    ZeFormatDesc = {ZeImageFormatLayout,       ZeImageFormatType,
                    ZE_IMAGE_FORMAT_SWIZZLE_R, ZE_IMAGE_FORMAT_SWIZZLE_0,
                    ZE_IMAGE_FORMAT_SWIZZLE_0, ZE_IMAGE_FORMAT_SWIZZLE_1};
    break;
  case UR_IMAGE_CHANNEL_ORDER_A:
    ZeFormatDesc = {ZeImageFormatLayout,       ZeImageFormatType,
                    ZE_IMAGE_FORMAT_SWIZZLE_A, ZE_IMAGE_FORMAT_SWIZZLE_0,
                    ZE_IMAGE_FORMAT_SWIZZLE_0, ZE_IMAGE_FORMAT_SWIZZLE_1};
    break;
  case UR_IMAGE_CHANNEL_ORDER_RG:
    ZeFormatDesc = {ZeImageFormatLayout,       ZeImageFormatType,
                    ZE_IMAGE_FORMAT_SWIZZLE_R, ZE_IMAGE_FORMAT_SWIZZLE_G,
                    ZE_IMAGE_FORMAT_SWIZZLE_0, ZE_IMAGE_FORMAT_SWIZZLE_1};
    break;
  case UR_IMAGE_CHANNEL_ORDER_RA:
    ZeFormatDesc = {ZeImageFormatLayout,       ZeImageFormatType,
                    ZE_IMAGE_FORMAT_SWIZZLE_R, ZE_IMAGE_FORMAT_SWIZZLE_A,
                    ZE_IMAGE_FORMAT_SWIZZLE_0, ZE_IMAGE_FORMAT_SWIZZLE_1};
    break;
  case UR_IMAGE_CHANNEL_ORDER_RX:
    ZeFormatDesc = {ZeImageFormatLayout,       ZeImageFormatType,
                    ZE_IMAGE_FORMAT_SWIZZLE_R, ZE_IMAGE_FORMAT_SWIZZLE_X,
                    ZE_IMAGE_FORMAT_SWIZZLE_0, ZE_IMAGE_FORMAT_SWIZZLE_1};
    break;
  case UR_IMAGE_CHANNEL_ORDER_RGB:
    ZeFormatDesc = {ZeImageFormatLayout,       ZeImageFormatType,
                    ZE_IMAGE_FORMAT_SWIZZLE_R, ZE_IMAGE_FORMAT_SWIZZLE_G,
                    ZE_IMAGE_FORMAT_SWIZZLE_B, ZE_IMAGE_FORMAT_SWIZZLE_1};
    break;
  case UR_IMAGE_CHANNEL_ORDER_RGX:
    ZeFormatDesc = {ZeImageFormatLayout,       ZeImageFormatType,
                    ZE_IMAGE_FORMAT_SWIZZLE_R, ZE_IMAGE_FORMAT_SWIZZLE_G,
                    ZE_IMAGE_FORMAT_SWIZZLE_X, ZE_IMAGE_FORMAT_SWIZZLE_1};
    break;
  case UR_IMAGE_CHANNEL_ORDER_RGBA:
  case UR_IMAGE_CHANNEL_ORDER_SRGBA:
    ZeFormatDesc = {ZeImageFormatLayout,       ZeImageFormatType,
                    ZE_IMAGE_FORMAT_SWIZZLE_R, ZE_IMAGE_FORMAT_SWIZZLE_G,
                    ZE_IMAGE_FORMAT_SWIZZLE_B, ZE_IMAGE_FORMAT_SWIZZLE_A};
    break;
  case UR_IMAGE_CHANNEL_ORDER_RGBX:
    ZeFormatDesc = {ZeImageFormatLayout,       ZeImageFormatType,
                    ZE_IMAGE_FORMAT_SWIZZLE_R, ZE_IMAGE_FORMAT_SWIZZLE_G,
                    ZE_IMAGE_FORMAT_SWIZZLE_B, ZE_IMAGE_FORMAT_SWIZZLE_X};
    break;
  case UR_IMAGE_CHANNEL_ORDER_BGRA:
    ZeFormatDesc = {ZeImageFormatLayout,       ZeImageFormatType,
                    ZE_IMAGE_FORMAT_SWIZZLE_B, ZE_IMAGE_FORMAT_SWIZZLE_G,
                    ZE_IMAGE_FORMAT_SWIZZLE_R, ZE_IMAGE_FORMAT_SWIZZLE_A};
    break;
  case UR_IMAGE_CHANNEL_ORDER_ARGB:
    ZeFormatDesc = {ZeImageFormatLayout,       ZeImageFormatType,
                    ZE_IMAGE_FORMAT_SWIZZLE_A, ZE_IMAGE_FORMAT_SWIZZLE_R,
                    ZE_IMAGE_FORMAT_SWIZZLE_G, ZE_IMAGE_FORMAT_SWIZZLE_B};
    break;
  case UR_IMAGE_CHANNEL_ORDER_ABGR:
    ZeFormatDesc = {ZeImageFormatLayout,       ZeImageFormatType,
                    ZE_IMAGE_FORMAT_SWIZZLE_A, ZE_IMAGE_FORMAT_SWIZZLE_B,
                    ZE_IMAGE_FORMAT_SWIZZLE_G, ZE_IMAGE_FORMAT_SWIZZLE_R};
    break;
  default:
    UR_LOG(ERR, "ur2zeImageDesc: unsupported image channel order");
    return UR_RESULT_ERROR_UNSUPPORTED_IMAGE_FORMAT;
  }
  ze_image_type_t ZeImageType;
  switch (ImageDesc->type) {
  case UR_MEM_TYPE_IMAGE1D:
    ZeImageType = ZE_IMAGE_TYPE_1D;
    break;
  case UR_MEM_TYPE_IMAGE2D:
    ZeImageType = ZE_IMAGE_TYPE_2D;
    break;
  case UR_MEM_TYPE_IMAGE3D:
    ZeImageType = ZE_IMAGE_TYPE_3D;
    break;
  case UR_MEM_TYPE_IMAGE1D_ARRAY:
    ZeImageType = ZE_IMAGE_TYPE_1DARRAY;
    break;
  case UR_MEM_TYPE_IMAGE2D_ARRAY:
    ZeImageType = ZE_IMAGE_TYPE_2DARRAY;
    break;
  default:
    UR_LOG(ERR, "ur2zeImageDesc: unsupported image type");
    return UR_RESULT_ERROR_INVALID_IMAGE_FORMAT_DESCRIPTOR;
  }
  ZeImageDesc.stype = ZE_STRUCTURE_TYPE_IMAGE_DESC;
  // ImageDesc->pNext is a UR chain, which Level Zero cannot parse.
  ZeImageDesc.pNext = nullptr;
  ZeImageDesc.flags = 0;
  ZeImageDesc.type = ZeImageType;
  ZeImageDesc.format = ZeFormatDesc;
  ZeImageDesc.width = ur_cast<uint64_t>(ImageDesc->width);
  ZeImageDesc.height =
      std::max(ur_cast<uint64_t>(ImageDesc->height), (uint64_t)1);
  ZeImageDesc.depth =
      std::max(ur_cast<uint64_t>(ImageDesc->depth), (uint64_t)1);

  ZeImageDesc.arraylevels = ur_cast<uint32_t>(ImageDesc->arraySize);
  ZeImageDesc.miplevels = ImageDesc->numMipLevel;
  return UR_RESULT_SUCCESS;
}

ur_result_t getImageRegionHelper(ze_image_desc_t ZeImageDesc,
                                 ur_rect_offset_t *Origin,
                                 ur_rect_region_t *Region,
                                 ze_image_region_t &ZeRegion) {
  UR_ASSERT(Origin, UR_RESULT_ERROR_INVALID_VALUE);
  UR_ASSERT(Region, UR_RESULT_ERROR_INVALID_VALUE);

#ifndef NDEBUG
  // Validate Origin constraints based on image type
  UR_ASSERT((ZeImageDesc.type == ZE_IMAGE_TYPE_1D && Origin->y == 0 &&
             Origin->z == 0) ||
                (ZeImageDesc.type == ZE_IMAGE_TYPE_1DARRAY && Origin->y == 0) ||
                (ZeImageDesc.type == ZE_IMAGE_TYPE_2D && Origin->z == 0) ||
                (ZeImageDesc.type == ZE_IMAGE_TYPE_2DARRAY) ||
                (ZeImageDesc.type == ZE_IMAGE_TYPE_3D),
            UR_RESULT_ERROR_INVALID_VALUE);

  // Validate Region width is non-zero
  UR_ASSERT(Region->width != 0, UR_RESULT_ERROR_INVALID_VALUE);

  // Validate Region depth for 1D arrays contains layer count
  UR_ASSERT(ZeImageDesc.type != ZE_IMAGE_TYPE_1DARRAY || Region->depth != 0,
            UR_RESULT_ERROR_INVALID_VALUE);

  // Validate Region depth for 2D arrays contains layer count
  UR_ASSERT(ZeImageDesc.type != ZE_IMAGE_TYPE_2DARRAY || Region->depth != 0,
            UR_RESULT_ERROR_INVALID_VALUE);
#endif // !NDEBUG

  uint32_t OriginX = ur_cast<uint32_t>(Origin->x);
  uint32_t OriginY = ur_cast<uint32_t>(Origin->y);
  uint32_t OriginZ = ur_cast<uint32_t>(Origin->z);

  uint32_t Width = ur_cast<uint32_t>(Region->width);
  uint32_t Height = ur_cast<uint32_t>(Region->height);
  uint32_t Depth = ur_cast<uint32_t>(Region->depth);

  // Normalize Region dimensions based on image type
  if (ZeImageDesc.type == ZE_IMAGE_TYPE_1D) {
    // 1D images: height and depth must be 1
    Height = 1;
    Depth = 1;
  } else if (ZeImageDesc.type == ZE_IMAGE_TYPE_1DARRAY) {
    // UR uses depth for 1D array layers, but Level Zero uses height
    OriginY = OriginZ;
    OriginZ = 0;
    Height = Depth;
    Depth = 1;
  } else if (ZeImageDesc.type == ZE_IMAGE_TYPE_2D) {
    // 2D images: depth must be 1
    Depth = 1;
  }

  ZeRegion = {OriginX, OriginY, OriginZ, Width, Height, Depth};

  return UR_RESULT_SUCCESS;
}

// ur_rect_offset_t and ur_rect_region_t describe their first component as
// bytes, whilst ze_image_region_t uses pixels.
//
// However, the getImageRegionHelper above is used for both bindless and regular
// images and APIs for the latter explicitly document that ur_rect_offset_t and
// ur_rect_region_t are misused and all their component are treated as pixels.
//
// As such, a new helper function for translation between UR and L0 formats is
// introduced instead of modifying the existing one above.
static ur_result_t getZeImageRegionHelper(ze_image_desc_t ZeImageDesc,
                                          size_t PixelSizeInBytes,
                                          ur_rect_offset_t *Origin,
                                          ur_rect_region_t *Region,
                                          ze_image_region_t &ZeRegion) {
  UR_CALL(getImageRegionHelper(ZeImageDesc, Origin, Region, ZeRegion));
  ZeRegion.originX /= PixelSizeInBytes;
  ZeRegion.width /= PixelSizeInBytes;

  return UR_RESULT_SUCCESS;
}

ur_result_t bindlessImagesHandleCopyFlags(
    const void *pSrc, void *pDst, const ur_image_desc_t *pSrcImageDesc,
    const ur_image_desc_t *pDstImageDesc,
    const ur_image_format_t *pSrcImageFormat,
    const ur_image_format_t *pDstImageFormat,
    ur_exp_image_copy_region_t *pCopyRegion,
    /* unused */ ur_exp_image_copy_flags_t,
    ur_exp_image_copy_input_types_t copyImageInputTypes,
    ze_command_list_handle_t ZeCommandList, ze_event_handle_t zeSignalEvent,
    uint32_t numWaitEvents, ze_event_handle_t *phWaitEvents) {

  ZeStruct<ze_image_desc_t> zeSrcImageDesc;
  UR_CALL(ur2zeImageDesc(pSrcImageFormat, pSrcImageDesc, zeSrcImageDesc));
  uint32_t SrcPixelSizeInBytes = getPixelSizeBytes(pSrcImageFormat);
  uint32_t DstPixelSizeInBytes = getPixelSizeBytes(pDstImageFormat);

  // Level Zero does not use terms device and host, but instead operates on
  // terms image and memory.
  // Image means ze_image_handle_t, memory means regular pointer.
  // The choice of API to call depends on input types, not on the copy
  // direction.

  switch (copyImageInputTypes) {
  case UR_EXP_IMAGE_COPY_INPUT_TYPES_MEM_TO_MEM: {
    // Copy between (possibly) pitched USM regions
    ze_copy_region_t ZeDstRegion = {(uint32_t)pCopyRegion->dstOffset.x,
                                    (uint32_t)pCopyRegion->dstOffset.y,
                                    (uint32_t)pCopyRegion->dstOffset.z,
                                    (uint32_t)pCopyRegion->copyExtent.width,
                                    (uint32_t)pCopyRegion->copyExtent.height,
                                    (uint32_t)pCopyRegion->copyExtent.depth};
    ze_copy_region_t ZeSrcRegion = {(uint32_t)pCopyRegion->srcOffset.x,
                                    (uint32_t)pCopyRegion->srcOffset.y,
                                    (uint32_t)pCopyRegion->srcOffset.z,
                                    (uint32_t)pCopyRegion->copyExtent.width,
                                    (uint32_t)pCopyRegion->copyExtent.height,
                                    (uint32_t)pCopyRegion->copyExtent.depth};
    // This function could have been called to perform a copy of a 1D image and
    // copy region height could be set to 0 in this case. L0 doesn't like that,
    // so we adjust it so that copy region is a valid 2D region
    if (ZeSrcRegion.height == 0)
      ZeSrcRegion.height = 1;
    if (ZeDstRegion.height == 0)
      ZeDstRegion.height = 1;
    // Strictly speaking, zeCommandListAppendMemoryCopyRegion is only for 2D and
    // 3D copies and as such, row pitch arguments are non-optional.
    // Since urBindlessImagesImageCopy can also be called for 1D images for
    // which row pitch is zero, we calculate it ourselves.
    uint32_t DstRowPitch =
        std::max(pDstImageDesc->rowPitch, pCopyRegion->copyExtent.width);
    uint32_t SrcRowPitch =
        std::max(pSrcImageDesc->rowPitch, pCopyRegion->copyExtent.width);
    uint32_t DstSlicePitch = DstRowPitch * pDstImageDesc->height;
    uint32_t SrcSlicePitch = SrcRowPitch * pSrcImageDesc->height;
    ZE2UR_CALL(zeCommandListAppendMemoryCopyRegion,
               (ZeCommandList, pDst, &ZeDstRegion, DstRowPitch, DstSlicePitch,
                pSrc, &ZeSrcRegion, SrcRowPitch, SrcSlicePitch, zeSignalEvent,
                numWaitEvents, phWaitEvents));
    return UR_RESULT_SUCCESS;
  }
  case UR_EXP_IMAGE_COPY_INPUT_TYPES_IMAGE_TO_IMAGE: {
    // Copy between two ze_image_handle_t's
    ze_image_region_t DstRegion;
    UR_CALL(getZeImageRegionHelper(zeSrcImageDesc, DstPixelSizeInBytes,
                                   &pCopyRegion->dstOffset,
                                   &pCopyRegion->copyExtent, DstRegion));

    ze_image_region_t SrcRegion;
    UR_CALL(getZeImageRegionHelper(zeSrcImageDesc, SrcPixelSizeInBytes,
                                   &pCopyRegion->srcOffset,
                                   &pCopyRegion->copyExtent, SrcRegion));

    auto *urImgSrc = reinterpret_cast<const ur_bindless_mem_handle_t *>(pSrc);
    auto *urImgDst = reinterpret_cast<ur_bindless_mem_handle_t *>(pDst);

    ZE2UR_CALL(zeCommandListAppendImageCopyRegion,
               (ZeCommandList, urImgDst->getZeImage(), urImgSrc->getZeImage(),
                &DstRegion, &SrcRegion, zeSignalEvent, numWaitEvents,
                phWaitEvents));

    return UR_RESULT_SUCCESS;
  }
  case UR_EXP_IMAGE_COPY_INPUT_TYPES_MEM_TO_IMAGE: {
    // Copy from USM to ze_image_handle_t
    ze_image_region_t DstRegion;
    UR_CALL(getZeImageRegionHelper(zeSrcImageDesc, DstPixelSizeInBytes,
                                   &pCopyRegion->dstOffset,
                                   &pCopyRegion->copyExtent, DstRegion));

    auto *urDstImg = static_cast<ur_bindless_mem_handle_t *>(pDst);

    const uint32_t SrcRowPitch = pSrcImageDesc->rowPitch;
    const uint32_t SrcSlicePitch = SrcRowPitch * pSrcImageDesc->height;
    const char *SrcPtr = static_cast<const char *>(pSrc) +
                         pCopyRegion->srcOffset.z * SrcSlicePitch +
                         pCopyRegion->srcOffset.y * SrcRowPitch +
                         pCopyRegion->srcOffset.x;

    ZE2UR_CALL(zeCommandListAppendImageCopyFromMemoryExt,
               (ZeCommandList, urDstImg->getZeImage(), SrcPtr, &DstRegion,
                SrcRowPitch, SrcSlicePitch, zeSignalEvent, numWaitEvents,
                phWaitEvents));
    return UR_RESULT_SUCCESS;
  }
  case UR_EXP_IMAGE_COPY_INPUT_TYPES_IMAGE_TO_MEM: {
    // Copy from ze_image_handle_t to USM
    ze_image_region_t SrcRegion;
    UR_CALL(getZeImageRegionHelper(zeSrcImageDesc, SrcPixelSizeInBytes,
                                   &pCopyRegion->srcOffset,
                                   &pCopyRegion->copyExtent, SrcRegion));

    auto *urSrcImg = reinterpret_cast<const ur_bindless_mem_handle_t *>(pSrc);

    const uint32_t DstRowPitch = pDstImageDesc->rowPitch;
    const uint32_t DstSlicePitch = DstRowPitch * pDstImageDesc->height;
    char *DstPtr =
        static_cast<char *>(pDst) + pCopyRegion->dstOffset.z * DstSlicePitch +
        pCopyRegion->dstOffset.y * DstRowPitch + pCopyRegion->dstOffset.x;
    ZE2UR_CALL(zeCommandListAppendImageCopyToMemoryExt,
               (ZeCommandList, DstPtr, urSrcImg->getZeImage(), &SrcRegion,
                DstRowPitch, DstSlicePitch, zeSignalEvent, numWaitEvents,
                phWaitEvents));
    return UR_RESULT_SUCCESS;
  }
  default:
    UR_LOG(ERR, "ur_queue_immediate_in_order_t::bindlessImagesImageCopyExp: "
                "unexpected inputs");
    return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
  }
}

bool verifyStandardImageSupport(
    const ur_device_handle_t hDevice, const ur_image_desc_t *pImageDesc,
    [[maybe_unused]] ur_exp_image_mem_type_t imageMemHandleType) {

  // Verify standard image dimensions are within device limits.
  if (pImageDesc->depth != 0 && pImageDesc->type == UR_MEM_TYPE_IMAGE3D) {
    if ((hDevice->ZeDeviceImageProperties->maxImageDims3D == 0) ||
        (pImageDesc->width >
         hDevice->ZeDeviceImageProperties->maxImageDims3D) ||
        (pImageDesc->height >
         hDevice->ZeDeviceImageProperties->maxImageDims3D) ||
        (pImageDesc->depth >
         hDevice->ZeDeviceImageProperties->maxImageDims3D)) {
      return false;
    }
  } else if (pImageDesc->height != 0 &&
             pImageDesc->type == UR_MEM_TYPE_IMAGE2D) {
    if (((hDevice->ZeDeviceImageProperties->maxImageDims2D == 0) ||
         (pImageDesc->width >
          hDevice->ZeDeviceImageProperties->maxImageDims2D) ||
         (pImageDesc->height >
          hDevice->ZeDeviceImageProperties->maxImageDims2D))) {
      return false;
    }
  } else if (pImageDesc->width != 0 &&
             pImageDesc->type == UR_MEM_TYPE_IMAGE1D) {
    if ((hDevice->ZeDeviceImageProperties->maxImageDims1D == 0) ||
        (pImageDesc->width >
         hDevice->ZeDeviceImageProperties->maxImageDims1D)) {
      return false;
    }
  }

  return true;
}

bool verifyMipmapImageSupport(
    [[maybe_unused]] const ur_device_handle_t hDevice,
    const ur_image_desc_t *pImageDesc,
    [[maybe_unused]] ur_exp_image_mem_type_t imageMemHandleType) {
  // Verify support for mipmap images.
  // LevelZero currently does not support mipmap images.
  if (pImageDesc->numMipLevel > 1) {
    return false;
  }

  return true;
}

bool verifyCubemapImageSupport(
    [[maybe_unused]] const ur_device_handle_t hDevice,
    const ur_image_desc_t *pImageDesc,
    [[maybe_unused]] ur_exp_image_mem_type_t imageMemHandleType) {
  // Verify support for cubemap images.
  // LevelZero current does not support cubemap images.
  if (pImageDesc->type == UR_MEM_TYPE_IMAGE_CUBEMAP_EXP) {
    return false;
  }

  return true;
}

bool verifyLayeredImageSupport(
    [[maybe_unused]] const ur_device_handle_t hDevice,
    const ur_image_desc_t *pImageDesc,
    ur_exp_image_mem_type_t imageMemHandleType) {
  // Verify support for layered images.
  // Bindless Images do not provide support for layered images/image arrays
  // backed by USM pointers.
  if (((pImageDesc->type == UR_MEM_TYPE_IMAGE1D_ARRAY) ||
       (pImageDesc->type == UR_MEM_TYPE_IMAGE2D_ARRAY)) &&
      imageMemHandleType == UR_EXP_IMAGE_MEM_TYPE_USM_POINTER) {
    return false;
  }

  return true;
}

bool verifyGatherImageSupport(
    [[maybe_unused]] const ur_device_handle_t hDevice,
    const ur_image_desc_t *pImageDesc,
    [[maybe_unused]] ur_exp_image_mem_type_t imageMemHandleType) {
  // Verify support for gather images.
  // LevelZero current does not support gather images.
  if (pImageDesc->type == UR_MEM_TYPE_IMAGE_GATHER_EXP) {
    return false;
  }

  return true;
}

bool verifyCommonImagePropertiesSupport(
    const ur_device_handle_t hDevice, const ur_image_desc_t *pImageDesc,
    const ur_image_format_t *pImageFormat,
    ur_exp_image_mem_type_t imageMemHandleType) {

  bool supported = true;

  supported &=
      verifyStandardImageSupport(hDevice, pImageDesc, imageMemHandleType);

  supported &=
      verifyMipmapImageSupport(hDevice, pImageDesc, imageMemHandleType);

  supported &=
      verifyLayeredImageSupport(hDevice, pImageDesc, imageMemHandleType);

  supported &=
      verifyCubemapImageSupport(hDevice, pImageDesc, imageMemHandleType);

  supported &=
      verifyGatherImageSupport(hDevice, pImageDesc, imageMemHandleType);

  // Verify 3-channel format support.
  // LevelZero allows 3-channel formats for `uchar` and `ushort`.
  if (is3ChannelOrder(pImageFormat->channelOrder)) {
    switch (pImageFormat->channelType) {
    default:
      return false;
    case UR_IMAGE_CHANNEL_TYPE_UNSIGNED_INT8:
    case UR_IMAGE_CHANNEL_TYPE_UNSIGNED_INT16:
      break;
    }
  }

  return supported;
}

ur_result_t urUSMPitchedAllocExp(::ur_context_handle_t hContextOpque,
                                 ::ur_device_handle_t hDeviceOpque,
                                 const ur_usm_desc_t *pUSMDesc,
                                 ::ur_usm_pool_handle_t pool,
                                 size_t widthInBytes, size_t height,
                                 size_t elementSizeBytes, void **ppMem,
                                 size_t *pResultPitch) {
  auto hContext = common_cast(hContextOpque);
  auto *hDevice = common_cast(hDeviceOpque);
  (void)hDevice;
  UR_ASSERT(hContext && hDevice, UR_RESULT_ERROR_INVALID_NULL_HANDLE);
  UR_ASSERT(widthInBytes != 0, UR_RESULT_ERROR_INVALID_USM_SIZE);
  UR_ASSERT(ppMem && pResultPitch, UR_RESULT_ERROR_INVALID_NULL_POINTER);

  if (!hDevice->Platform->ZeMemGetPitchFor2dImageExt.Supported) {
    return UR_RESULT_ERROR_INVALID_OPERATION;
  }

  size_t Width = widthInBytes / elementSizeBytes;
  size_t RowPitch;
  ze_device_handle_t ZeDeviceTranslated;
  ZE2UR_CALL(zelLoaderTranslateHandle, (ZEL_HANDLE_DEVICE, hDevice->ZeDevice,
                                        (void **)&ZeDeviceTranslated));
  ZE2UR_CALL(
      hDevice->Platform->ZeMemGetPitchFor2dImageExt.zeMemGetPitchFor2dImage,
      (hContext->getZeHandle(), ZeDeviceTranslated, Width, height,
       elementSizeBytes, &RowPitch));
  *pResultPitch = RowPitch;

  size_t Size = height * RowPitch;
  auto *ddi = ddiTableOf(hContextOpque);
  UR_CALL(ddi->USM.pfnDeviceAlloc(hContextOpque, common_cast(hDevice), pUSMDesc,
                                  pool, Size, ppMem));

  return UR_RESULT_SUCCESS;
}

ur_result_t urBindlessImagesImageAllocateExp(
    ::ur_context_handle_t hContextOpque, ::ur_device_handle_t hDeviceOpque,
    const ur_image_format_t *pImageFormat, const ur_image_desc_t *pImageDesc,
    ur_exp_image_mem_native_handle_t *phImageMem) {
  auto hContext = common_cast(hContextOpque);
  auto *hDevice = common_cast(hDeviceOpque);
  (void)hDevice;
  UR_ASSERT(hContext && hDevice, UR_RESULT_ERROR_INVALID_NULL_HANDLE);
  UR_ASSERT(pImageFormat && pImageDesc && phImageMem,
            UR_RESULT_ERROR_INVALID_NULL_POINTER);

  ZeStruct<ze_image_desc_t> ZeImageDesc;
  UR_CALL(ur2zeImageDesc(pImageFormat, pImageDesc, ZeImageDesc));

  ZeStruct<ze_image_bindless_exp_desc_t> ZeImageBindlessDesc;
  ZeImageBindlessDesc.flags = ZE_IMAGE_BINDLESS_EXP_FLAG_BINDLESS;
  ZeImageDesc.pNext = &ZeImageBindlessDesc;
  ZeStruct<ze_srgb_ext_desc_t> ZeSrgbDesc;
  chainSrgbIfNeeded(pImageFormat, ZeSrgbDesc, ZeImageDesc);

  UR_CALL(createUrImgFromZeImage(hContext->getZeHandle(), hDevice->ZeDevice,
                                 ZeImageDesc, phImageMem));
  return UR_RESULT_SUCCESS;
}

ur_result_t urBindlessImagesImageFreeExp(
    [[maybe_unused]] ::ur_context_handle_t hContextOpque,
    [[maybe_unused]] ::ur_device_handle_t hDeviceOpque,
    ur_exp_image_mem_native_handle_t hImageMem) {
  auto *hDevice = common_cast(hDeviceOpque);
  (void)hDevice;
  ur_bindless_mem_handle_t *urImg =
      reinterpret_cast<ur_bindless_mem_handle_t *>(hImageMem);
  delete urImg;
  return UR_RESULT_SUCCESS;
}

ur_result_t urBindlessImagesUnsampledImageCreateExp(
    ::ur_context_handle_t hContextOpque, ::ur_device_handle_t hDeviceOpque,
    ur_exp_image_mem_native_handle_t hImageMem,
    const ur_image_format_t *pImageFormat, const ur_image_desc_t *pImageDesc,
    ur_exp_image_native_handle_t *phImage) {
  auto *hDevice = common_cast(hDeviceOpque);
  (void)hDevice;
  UR_CALL(bindlessImagesCreateImpl(hContextOpque, hDevice, hImageMem,
                                   pImageFormat, pImageDesc, nullptr, phImage));
  return UR_RESULT_SUCCESS;
}

ur_result_t urBindlessImagesSampledImageCreateExp(
    ::ur_context_handle_t hContextOpque, ::ur_device_handle_t hDeviceOpque,
    ur_exp_image_mem_native_handle_t hImageMem,
    const ur_image_format_t *pImageFormat, const ur_image_desc_t *pImageDesc,
    const ur_sampler_desc_t *pSamplerDesc,
    ur_exp_image_native_handle_t *phImage) {
  auto *hDevice = common_cast(hDeviceOpque);
  (void)hDevice;
  UR_CALL(bindlessImagesCreateImpl(hContextOpque, hDevice, hImageMem,
                                   pImageFormat, pImageDesc, pSamplerDesc,
                                   phImage));
  return UR_RESULT_SUCCESS;
}

ur_result_t urBindlessImagesUnsampledImageHandleDestroyExp(
    ::ur_context_handle_t hContextOpque, ::ur_device_handle_t hDeviceOpque,
    ur_exp_image_native_handle_t hImage) {
  auto hContext = common_cast(hContextOpque);
  auto *hDevice = common_cast(hDeviceOpque);
  (void)hDevice;
  UR_ASSERT(hContext && hDevice && hImage, UR_RESULT_ERROR_INVALID_NULL_HANDLE);

  // Exclusive lock: the map below is mutated; unlock() (not release()) is
  // required so the device mutex is actually released afterwards.
  std::unique_lock<ur_shared_mutex> Lock(hDevice->Mutex);
  auto item = hDevice->ZeOffsetToImageHandleMap.find(hImage);

  if (item != hDevice->ZeOffsetToImageHandleMap.end()) {
    auto *handle = item->second;
    hDevice->ZeOffsetToImageHandleMap.erase(item);
    Lock.unlock();
    ZE2UR_CALL(zeImageDestroy, (handle));
  } else {
    Lock.unlock();
    return UR_RESULT_ERROR_INVALID_NULL_HANDLE;
  }

  return UR_RESULT_SUCCESS;
}

ur_result_t urBindlessImagesSampledImageHandleDestroyExp(
    ::ur_context_handle_t hContextOpque, ::ur_device_handle_t hDeviceOpque,
    ur_exp_image_native_handle_t hImage) {
  auto *hDevice = common_cast(hDeviceOpque);
  (void)hDevice;
  // Sampled image is a combination of unsampled image and sampler.
  // The sampler is tied to the image on creation, and is destroyed together
  // with the image.
  return ur::level_zero::urBindlessImagesUnsampledImageHandleDestroyExp(
      hContextOpque, hDeviceOpque, hImage);
}

ur_result_t
urBindlessImagesMipmapFreeExp(::ur_context_handle_t hContextOpque,
                              ::ur_device_handle_t hDeviceOpque,
                              ur_exp_image_mem_native_handle_t hMem) {
  auto *hDevice = common_cast(hDeviceOpque);
  (void)hDevice;
  return ur::level_zero::urBindlessImagesImageFreeExp(hContextOpque,
                                                      hDeviceOpque, hMem);
}

ur_result_t urBindlessImagesImageGetInfoExp(
    ::ur_context_handle_t, ur_exp_image_mem_native_handle_t hImageMem,
    ur_image_info_t propName, void *pPropValue, size_t *pPropSizeRet) {
  UR_ASSERT(hImageMem, UR_RESULT_ERROR_INVALID_NULL_HANDLE);
  UR_ASSERT(UR_IMAGE_INFO_DEPTH >= propName,
            UR_RESULT_ERROR_INVALID_ENUMERATION);
  UR_ASSERT(pPropValue || pPropSizeRet, UR_RESULT_ERROR_INVALID_NULL_POINTER);

  ur_bindless_mem_handle_t *urImg =
      reinterpret_cast<ur_bindless_mem_handle_t *>(hImageMem);

  switch (propName) {
  case UR_IMAGE_INFO_WIDTH:
    if (pPropValue) {
      *(uint64_t *)pPropValue = urImg->getWidth(); /* Desc.width; */
    }
    if (pPropSizeRet) {
      *pPropSizeRet = sizeof(uint64_t);
    }
    return UR_RESULT_SUCCESS;
  case UR_IMAGE_INFO_HEIGHT:
    if (pPropValue) {
      *(uint32_t *)pPropValue = urImg->getHeight(); /* Desc.height; */
    }
    if (pPropSizeRet) {
      *pPropSizeRet = sizeof(uint32_t);
    }
    return UR_RESULT_SUCCESS;
  case UR_IMAGE_INFO_DEPTH:
    if (pPropValue) {
      *(uint32_t *)pPropValue = urImg->getDepth(); /* Desc.depth; */
    }
    if (pPropSizeRet) {
      *pPropSizeRet = sizeof(uint32_t);
    }
    return UR_RESULT_SUCCESS;
  case UR_IMAGE_INFO_FORMAT:
    if (pPropValue) {
      ur_image_format_t UrImageFormat;
      UR_CALL(ze2urImageFormat(urImg->getFormat(), &UrImageFormat));
      if (urImg->isSrgb())
        UrImageFormat.channelOrder = UR_IMAGE_CHANNEL_ORDER_SRGBA;
      *(ur_image_format_t *)pPropValue = UrImageFormat;
    }
    if (pPropSizeRet) {
      *pPropSizeRet = sizeof(ur_image_format_t);
    }
    return UR_RESULT_SUCCESS;
  default:
    return UR_RESULT_ERROR_INVALID_VALUE;
  }
}

ur_result_t urBindlessImagesMipmapGetLevelExp(
    ::ur_context_handle_t /*hContext*/, ::ur_device_handle_t /*hDevice*/,
    ur_exp_image_mem_native_handle_t /*hImageMem*/, uint32_t /*mipmapLevel*/,
    ur_exp_image_mem_native_handle_t * /*phImageMem*/) {
  UR_LOG_LEGACY(ERR,
                logger::LegacyMessage("[UR][L0] {} function not implemented!"),
                "{} function not implemented!", __FUNCTION__);
  return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
}

ur_result_t urBindlessImagesImportExternalMemoryExp(
    ::ur_context_handle_t hContextOpque, ::ur_device_handle_t hDeviceOpque,
    size_t size, ur_exp_external_mem_type_t memHandleType,
    ur_exp_external_mem_desc_t *pExternalMemDesc,
    ::ur_exp_external_mem_handle_t *phExternalMem) {
  auto hContext = common_cast(hContextOpque);
  auto *hDevice = common_cast(hDeviceOpque);
  (void)hDevice;

  UR_ASSERT(hContext && hDevice, UR_RESULT_ERROR_INVALID_NULL_HANDLE);
  UR_ASSERT(pExternalMemDesc && phExternalMem,
            UR_RESULT_ERROR_INVALID_NULL_POINTER);

  struct ur_ze_external_memory_data *externalMemoryData =
      new struct ur_ze_external_memory_data;

  void *pNext = const_cast<void *>(pExternalMemDesc->pNext);
  while (pNext != nullptr) {
    const ur_base_desc_t *BaseDesc = static_cast<const ur_base_desc_t *>(pNext);
    if (BaseDesc->stype == UR_STRUCTURE_TYPE_EXP_FILE_DESCRIPTOR) {
      ze_external_memory_import_fd_t *importFd =
          new ze_external_memory_import_fd_t;
      importFd->stype = ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMPORT_FD;
      importFd->pNext = nullptr;
      auto FileDescriptor =
          static_cast<const ur_exp_file_descriptor_t *>(pNext);
      importFd->fd = FileDescriptor->fd;
      switch (memHandleType) {
      case UR_EXP_EXTERNAL_MEM_TYPE_OPAQUE_FD:
        importFd->flags = ZE_EXTERNAL_MEMORY_TYPE_FLAG_OPAQUE_FD;
        break;
      case UR_EXP_EXTERNAL_MEM_TYPE_DMA_BUF:
        importFd->flags = ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF;
        break;
      default:
        delete importFd;
        delete externalMemoryData;
        return UR_RESULT_ERROR_INVALID_VALUE;
      }
      externalMemoryData->importExtensionDesc = importFd;
      externalMemoryData->type = UR_ZE_EXTERNAL_OPAQUE_FD;
    } else if (BaseDesc->stype == UR_STRUCTURE_TYPE_EXP_WIN32_HANDLE ||
               BaseDesc->stype == UR_STRUCTURE_TYPE_EXP_WIN32_NAME) {
      ze_external_memory_import_win32_handle_t *importWin32 =
          new ze_external_memory_import_win32_handle_t;
      importWin32->stype = ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMPORT_WIN32;
      importWin32->pNext = nullptr;
      importWin32->handle = nullptr;
      importWin32->name = nullptr;

      if (BaseDesc->stype == UR_STRUCTURE_TYPE_EXP_WIN32_HANDLE) {
        auto Win32Handle = static_cast<const ur_exp_win32_handle_t *>(pNext);
        if (Win32Handle->handle == nullptr) {
          delete importWin32;
          delete externalMemoryData;
          return UR_RESULT_ERROR_INVALID_VALUE;
        }
        importWin32->handle = Win32Handle->handle;
      } else {
        auto Win32Name = static_cast<const ur_exp_win32_name_t *>(pNext);
        if (Win32Name->name == nullptr) {
          delete importWin32;
          delete externalMemoryData;
          return UR_RESULT_ERROR_INVALID_VALUE;
        }
        // L0's ze_external_memory_import_win32_handle_t::name is const void*
        // and NEO consumes the wide string (LPCWSTR) as-is. Only the semaphore
        // path (const char* name) needs the UTF-8 conversion.
#ifdef _WIN32
        externalMemoryData->win32NameStorage =
            static_cast<const wchar_t *>(Win32Name->name);
        importWin32->name = externalMemoryData->win32NameStorage.c_str();
#else
        delete importWin32;
        delete externalMemoryData;
        return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
#endif
      }

      switch (memHandleType) {
      case UR_EXP_EXTERNAL_MEM_TYPE_WIN32_NT:
        importWin32->flags = ZE_EXTERNAL_MEMORY_TYPE_FLAG_OPAQUE_WIN32;
        break;
      case UR_EXP_EXTERNAL_MEM_TYPE_WIN32_NT_DX12_RESOURCE:
        importWin32->flags = ZE_EXTERNAL_MEMORY_TYPE_FLAG_D3D12_RESOURCE;
        break;
      case UR_EXP_EXTERNAL_MEM_TYPE_WIN32_NT_DX11_RESOURCE:
        importWin32->flags = ZE_EXTERNAL_MEMORY_TYPE_FLAG_D3D11_TEXTURE;
        break;
      default:
        delete importWin32;
        delete externalMemoryData;
        return UR_RESULT_ERROR_INVALID_VALUE;
      }
      externalMemoryData->importExtensionDesc = importWin32;
      externalMemoryData->type = UR_ZE_EXTERNAL_WIN32;
    }
    pNext = const_cast<void *>(BaseDesc->pNext);
  }
  externalMemoryData->size = size;

  *phExternalMem =
      reinterpret_cast<ur_exp_external_mem_handle_t>(externalMemoryData);
  return UR_RESULT_SUCCESS;
}

ur_result_t urBindlessImagesMapExternalArrayExp(
    ::ur_context_handle_t hContextOpque, ::ur_device_handle_t hDeviceOpque,
    const ur_image_format_t *pImageFormat, const ur_image_desc_t *pImageDesc,
    ::ur_exp_external_mem_handle_t hExternalMem,
    ur_exp_image_mem_native_handle_t *phImageMem) {
  auto hContext = common_cast(hContextOpque);
  auto *hDevice = common_cast(hDeviceOpque);
  (void)hDevice;

  UR_ASSERT(hContext && hDevice && hExternalMem,
            UR_RESULT_ERROR_INVALID_NULL_HANDLE);
  UR_ASSERT(pImageFormat && pImageDesc, UR_RESULT_ERROR_INVALID_NULL_POINTER);

  struct ur_ze_external_memory_data *externalMemoryData =
      reinterpret_cast<ur_ze_external_memory_data *>(hExternalMem);

  ze_image_bindless_exp_desc_t ZeImageBindlessDesc = {};
  ZeImageBindlessDesc.stype = ZE_STRUCTURE_TYPE_BINDLESS_IMAGE_EXP_DESC;

  ZeStruct<ze_image_desc_t> ZeImageDesc;
  UR_CALL(ur2zeImageDesc(pImageFormat, pImageDesc, ZeImageDesc));

  ZeImageBindlessDesc.pNext = externalMemoryData->importExtensionDesc;
  ZeImageBindlessDesc.flags = ZE_IMAGE_BINDLESS_EXP_FLAG_BINDLESS;
  ZeImageDesc.pNext = &ZeImageBindlessDesc;
  ZeStruct<ze_srgb_ext_desc_t> ZeSrgbDesc;
  chainSrgbIfNeeded(pImageFormat, ZeSrgbDesc, ZeImageDesc);

  UR_CALL(createUrImgFromZeImage(hContext->getZeHandle(), hDevice->ZeDevice,
                                 ZeImageDesc, phImageMem));

  return UR_RESULT_SUCCESS;
}

ur_result_t urBindlessImagesReleaseExternalMemoryExp(
    ::ur_context_handle_t hContextOpque, ::ur_device_handle_t hDeviceOpque,
    ::ur_exp_external_mem_handle_t hExternalMem) {
  auto hContext = common_cast(hContextOpque);
  auto *hDevice = common_cast(hDeviceOpque);
  (void)hDevice;

  UR_ASSERT(hContext && hDevice && hExternalMem,
            UR_RESULT_ERROR_INVALID_NULL_HANDLE);

  struct ur_ze_external_memory_data *externalMemoryData =
      reinterpret_cast<ur_ze_external_memory_data *>(hExternalMem);

  switch (externalMemoryData->type) {
  case UR_ZE_EXTERNAL_OPAQUE_FD:
    delete (reinterpret_cast<ze_external_memory_import_fd_t *>(
        externalMemoryData->importExtensionDesc));
    break;
  case UR_ZE_EXTERNAL_WIN32:
    delete (reinterpret_cast<ze_external_memory_import_win32_handle_t *>(
        externalMemoryData->importExtensionDesc));
    break;
  default:
    return UR_RESULT_ERROR_INVALID_VALUE;
  }

  delete (externalMemoryData);

  return UR_RESULT_SUCCESS;
}

ur_result_t urBindlessImagesImportExternalSemaphoreExp(
    ::ur_context_handle_t hContextOpque, ::ur_device_handle_t hDeviceOpque,
    ur_exp_external_semaphore_type_t semHandleType,
    ur_exp_external_semaphore_desc_t *pExternalSemaphoreDesc,
    ::ur_exp_external_semaphore_handle_t *phExternalSemaphoreHandle) {
  auto hContext = common_cast(hContextOpque);
  auto *hDevice = common_cast(hDeviceOpque);
  (void)hDevice;

  auto UrPlatform = hContext->getPlatform();
  if (UrPlatform->ZeExternalSemaphoreExt.Supported == false) {
    UR_LOG_LEGACY(ERR, logger::LegacyMessage("[UR][L0] "),
                  " {} function not supported!", __FUNCTION__);
    return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
  }
  ze_external_semaphore_ext_desc_t SemDesc = {
      ZE_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_EXT_DESC, nullptr,
      ZE_EXTERNAL_SEMAPHORE_EXT_FLAG_OPAQUE_FD};
  ze_external_semaphore_ext_handle_t ExtSemaphoreHandle;
  ze_external_semaphore_fd_ext_desc_t FDExpDesc = {
      ZE_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_FD_EXT_DESC, nullptr, 0};
  ze_external_semaphore_win32_ext_desc_t Win32ExpDesc = {
      ZE_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_WIN32_EXT_DESC, nullptr, nullptr,
      nullptr};
#ifdef _WIN32
  // Backing storage for Win32ExpDesc.name; must outlive the L0 import call.
  std::string Utf8NameStorage;
#endif
  void *pNext = const_cast<void *>(pExternalSemaphoreDesc->pNext);
  while (pNext != nullptr) {
    const ur_base_desc_t *BaseDesc = static_cast<const ur_base_desc_t *>(pNext);
    if (BaseDesc->stype == UR_STRUCTURE_TYPE_EXP_FILE_DESCRIPTOR) {
      auto FileDescriptor =
          static_cast<const ur_exp_file_descriptor_t *>(pNext);
      FDExpDesc.fd = FileDescriptor->fd;
      SemDesc.pNext = &FDExpDesc;
      switch (semHandleType) {
      case UR_EXP_EXTERNAL_SEMAPHORE_TYPE_OPAQUE_FD:
        SemDesc.flags = ZE_EXTERNAL_SEMAPHORE_EXT_FLAG_OPAQUE_FD;
        break;
      case UR_EXP_EXTERNAL_SEMAPHORE_TYPE_TIMELINE_FD:
        SemDesc.flags = ZE_EXTERNAL_SEMAPHORE_EXT_FLAG_VK_TIMELINE_SEMAPHORE_FD;
        break;
      default:
        return UR_RESULT_ERROR_INVALID_VALUE;
      }
    } else if (BaseDesc->stype == UR_STRUCTURE_TYPE_EXP_WIN32_HANDLE ||
               BaseDesc->stype == UR_STRUCTURE_TYPE_EXP_WIN32_NAME) {
      SemDesc.pNext = &Win32ExpDesc;
      switch (semHandleType) {
      case UR_EXP_EXTERNAL_SEMAPHORE_TYPE_WIN32_NT:
        SemDesc.flags = ZE_EXTERNAL_SEMAPHORE_EXT_FLAG_OPAQUE_WIN32;
        break;
      case UR_EXP_EXTERNAL_SEMAPHORE_TYPE_WIN32_NT_DX12_FENCE:
        SemDesc.flags = ZE_EXTERNAL_SEMAPHORE_EXT_FLAG_D3D12_FENCE;
        break;
      case UR_EXP_EXTERNAL_SEMAPHORE_TYPE_WIN32_NT_DX11_FENCE:
        SemDesc.flags = ZE_EXTERNAL_SEMAPHORE_EXT_FLAG_D3D11_FENCE;
        break;
      case UR_EXP_EXTERNAL_SEMAPHORE_TYPE_TIMELINE_WIN32_NT:
        SemDesc.flags =
            ZE_EXTERNAL_SEMAPHORE_EXT_FLAG_VK_TIMELINE_SEMAPHORE_WIN32;
        break;
      default:
        return UR_RESULT_ERROR_INVALID_VALUE;
      }
      if (BaseDesc->stype == UR_STRUCTURE_TYPE_EXP_WIN32_HANDLE) {
        auto Win32Handle = static_cast<const ur_exp_win32_handle_t *>(pNext);
        if (Win32Handle->handle == nullptr) {
          return UR_RESULT_ERROR_INVALID_VALUE;
        }
        Win32ExpDesc.handle = Win32Handle->handle;
        Win32ExpDesc.name = nullptr;
      } else {
        auto Win32Name = static_cast<const ur_exp_win32_name_t *>(pNext);
        if (Win32Name->name == nullptr) {
          return UR_RESULT_ERROR_INVALID_VALUE;
        }
        // OPAQUE_WIN32 by name is a design non-goal: the export HANDLE is a
        // file mapping wrapping a driver-private sync-object name; callers
        // must resolve via HANDLE externally.
        if (semHandleType == UR_EXP_EXTERNAL_SEMAPHORE_TYPE_WIN32_NT) {
          return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
        }
#ifdef _WIN32
        Utf8NameStorage =
            wideToUtf8(static_cast<const wchar_t *>(Win32Name->name));
        if (Utf8NameStorage.empty()) {
          return UR_RESULT_ERROR_INVALID_VALUE;
        }
        Win32ExpDesc.name = Utf8NameStorage.c_str();
        Win32ExpDesc.handle = nullptr;
#else
        return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
#endif
      }
    }
    pNext = const_cast<void *>(BaseDesc->pNext);
  }

  ze_result_t ZeResult = ZE_CALL_NOCHECK(
      UrPlatform->ZeExternalSemaphoreExt.zexImportExternalSemaphoreExp,
      (hDevice->ZeDevice, &SemDesc, &ExtSemaphoreHandle));

  // A D3D11 fence shares the same NT-handle semantics as a D3D12 fence. Some
  // drivers do not yet accept ZE_EXTERNAL_SEMAPHORE_EXT_FLAG_D3D11_FENCE; retry
  // such handles as a D3D12 fence rather than failing the import.
  if (ZeResult == ZE_RESULT_ERROR_UNSUPPORTED_FEATURE &&
      SemDesc.flags == ZE_EXTERNAL_SEMAPHORE_EXT_FLAG_D3D11_FENCE) {
    SemDesc.flags = ZE_EXTERNAL_SEMAPHORE_EXT_FLAG_D3D12_FENCE;
    ZeResult = ZE_CALL_NOCHECK(
        UrPlatform->ZeExternalSemaphoreExt.zexImportExternalSemaphoreExp,
        (hDevice->ZeDevice, &SemDesc, &ExtSemaphoreHandle));
  }
  if (ZeResult != ZE_RESULT_SUCCESS)
    return ze2urResult(ZeResult);
  *phExternalSemaphoreHandle =
      (ur_exp_external_semaphore_handle_t)ExtSemaphoreHandle;

  return UR_RESULT_SUCCESS;
}

ur_result_t urBindlessImagesReleaseExternalSemaphoreExp(
    ::ur_context_handle_t hContextOpque,
    [[maybe_unused]] ::ur_device_handle_t hDeviceOpque,
    ::ur_exp_external_semaphore_handle_t hExternalSemaphore) {
  auto hContext = common_cast(hContextOpque);
  auto *hDevice = common_cast(hDeviceOpque);
  (void)hDevice;
  auto UrPlatform = hContext->getPlatform();
  if (UrPlatform->ZeExternalSemaphoreExt.Supported == false) {
    UR_LOG_LEGACY(ERR, logger::LegacyMessage("[UR][L0] "),
                  " {} function not supported!", __FUNCTION__);
    return UR_RESULT_ERROR_UNSUPPORTED_FEATURE;
  }
  ZE2UR_CALL(
      UrPlatform->ZeExternalSemaphoreExt.zexDeviceReleaseExternalSemaphoreExp,
      ((ze_external_semaphore_ext_handle_t)hExternalSemaphore));

  return UR_RESULT_SUCCESS;
}

ur_result_t urBindlessImagesMapExternalLinearMemoryExp(
    ::ur_context_handle_t hContextOpque, ::ur_device_handle_t hDeviceOpque,
    uint64_t offset, uint64_t size, ::ur_exp_external_mem_handle_t hExternalMem,
    void **phRetMem) {
  auto hContext = common_cast(hContextOpque);
  auto *hDevice = common_cast(hDeviceOpque);
  (void)hDevice;
  UR_ASSERT(hContext && hDevice && hExternalMem,
            UR_RESULT_ERROR_INVALID_NULL_HANDLE);
  UR_ASSERT(size, UR_RESULT_ERROR_INVALID_BUFFER_SIZE);

  struct ur_ze_external_memory_data *externalMemoryData =
      reinterpret_cast<ur_ze_external_memory_data *>(hExternalMem);
  UR_ASSERT(externalMemoryData && externalMemoryData->importExtensionDesc,
            UR_RESULT_ERROR_INVALID_NULL_POINTER);

  ze_device_mem_alloc_desc_t allocDesc = {};
  allocDesc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
  allocDesc.flags = 0;
  allocDesc.pNext = externalMemoryData->importExtensionDesc;
  void *mappedMemory;

  ze_result_t zeResult = ZE_CALL_NOCHECK(
      zeMemAllocDevice, (hContext->getZeHandle(), &allocDesc, size, 0,
                         hDevice->ZeDevice, &mappedMemory));
  if (zeResult != ZE_RESULT_SUCCESS) {
    return UR_RESULT_ERROR_OUT_OF_RESOURCES;
  }

  zeResult = zeContextMakeMemoryResident(hContext->getZeHandle(),
                                         hDevice->ZeDevice, mappedMemory, size);
  if (zeResult != ZE_RESULT_SUCCESS) {
    ZE_CALL_NOCHECK(zeMemFree, (hContext->getZeHandle(), mappedMemory));
    return UR_RESULT_ERROR_UNKNOWN;
  }

  *phRetMem = reinterpret_cast<void *>(
      reinterpret_cast<uintptr_t>(mappedMemory) + offset);

  return UR_RESULT_SUCCESS;
}

ur_result_t urBindlessImagesFreeMappedLinearMemoryExp(
    ::ur_context_handle_t hContextOpque,
    [[maybe_unused]] ::ur_device_handle_t hDeviceOpque, void *pMem) {
  auto hContext = common_cast(hContextOpque);
  auto *hDevice = common_cast(hDeviceOpque);
  (void)hDevice;
  UR_ASSERT(hContext, UR_RESULT_ERROR_INVALID_NULL_HANDLE);
  UR_ASSERT(pMem, UR_RESULT_ERROR_INVALID_NULL_POINTER);

  ZE2UR_CALL(zeMemFree, (hContext->getZeHandle(), pMem));
  return UR_RESULT_SUCCESS;
}

ur_result_t urBindlessImagesGetImageMemoryHandleTypeSupportExp(
    ::ur_context_handle_t hContextOpque, ::ur_device_handle_t hDeviceOpque,
    const ur_image_desc_t *pImageDesc, const ur_image_format_t *pImageFormat,
    ur_exp_image_mem_type_t imageMemHandleType, ur_bool_t *pSupportedRet) {
  auto hContext = common_cast(hContextOpque);
  auto *hDevice = common_cast(hDeviceOpque);
  (void)hDevice;
  UR_ASSERT(std::find(hContext->getDevices().begin(),
                      hContext->getDevices().end(),
                      hDevice) != hContext->getDevices().end(),
            UR_RESULT_ERROR_INVALID_CONTEXT);

  // Verify support for common image properties (dims, channel types, image
  // types, etc.).
  *pSupportedRet = verifyCommonImagePropertiesSupport(
      hDevice, pImageDesc, pImageFormat, imageMemHandleType);
  return UR_RESULT_SUCCESS;
}

ur_result_t urBindlessImagesGetImageUnsampledHandleSupportExp(
    ::ur_context_handle_t hContextOpque, ::ur_device_handle_t hDeviceOpque,
    const ur_image_desc_t *pImageDesc, const ur_image_format_t *pImageFormat,
    ur_exp_image_mem_type_t imageMemHandleType, ur_bool_t *pSupportedRet) {
  auto hContext = common_cast(hContextOpque);
  auto *hDevice = common_cast(hDeviceOpque);
  (void)hDevice;
  UR_ASSERT(std::find(hContext->getDevices().begin(),
                      hContext->getDevices().end(),
                      hDevice) != hContext->getDevices().end(),
            UR_RESULT_ERROR_INVALID_CONTEXT);

  // Currently the Bindless Images extension does not allow creation of
  // unsampled image handles from non-opaque (USM) memory.
  if (imageMemHandleType == UR_EXP_IMAGE_MEM_TYPE_USM_POINTER) {
    *pSupportedRet = false;
    return UR_RESULT_SUCCESS;
  }

  // Bindless Images do not allow creation of `unsampled_image_handle`s for
  // mipmap images.
  if (pImageDesc->numMipLevel > 1) {
    *pSupportedRet = false;
    return UR_RESULT_SUCCESS;
  }

  // Verify support for common image properties (dims, channel types, image
  // types, etc.).
  *pSupportedRet = verifyCommonImagePropertiesSupport(
      hDevice, pImageDesc, pImageFormat, imageMemHandleType);

  return UR_RESULT_SUCCESS;
}

ur_result_t urBindlessImagesGetImageSampledHandleSupportExp(
    ::ur_context_handle_t hContextOpque, ::ur_device_handle_t hDeviceOpque,
    const ur_image_desc_t *pImageDesc, const ur_image_format_t *pImageFormat,
    ur_exp_image_mem_type_t imageMemHandleType, ur_bool_t *pSupportedRet) {
  auto hContext = common_cast(hContextOpque);
  auto *hDevice = common_cast(hDeviceOpque);
  (void)hDevice;
  UR_ASSERT(std::find(hContext->getDevices().begin(),
                      hContext->getDevices().end(),
                      hDevice) != hContext->getDevices().end(),
            UR_RESULT_ERROR_INVALID_CONTEXT);

  // Verify support for common image properties (dims, channel types, image
  // types, etc.).
  *pSupportedRet = verifyCommonImagePropertiesSupport(
      hDevice, pImageDesc, pImageFormat, imageMemHandleType);

  return UR_RESULT_SUCCESS;
}

ur_result_t urBindlessImagesSupportsImportingHandleTypeExp(
    [[maybe_unused]] ::ur_device_handle_t hDeviceOpque,
    ur_exp_external_mem_type_t memHandleType, ur_bool_t *pSupportedRet) {
  auto *hDevice = common_cast(hDeviceOpque);
  (void)hDevice;
#if defined(_WIN32)
  *pSupportedRet =
      (memHandleType == UR_EXP_EXTERNAL_MEM_TYPE_WIN32_NT) ||
      (memHandleType == UR_EXP_EXTERNAL_MEM_TYPE_WIN32_NT_DX12_RESOURCE);
#else
  *pSupportedRet = (memHandleType == UR_EXP_EXTERNAL_MEM_TYPE_OPAQUE_FD) ||
                   (memHandleType == UR_EXP_EXTERNAL_MEM_TYPE_DMA_BUF);
#endif
  return UR_RESULT_SUCCESS;
}

} // namespace ur::level_zero
