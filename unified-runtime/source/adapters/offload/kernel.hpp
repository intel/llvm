//===----------- kernel.hpp - LLVM Offload Adapter  -----------------------===//
//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#pragma once

#include <OffloadAPI.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <unified-runtime/ur_api.h>
#include <vector>

#include "common.hpp"
#include "memory.hpp"

struct ur_kernel_handle_t_ : RefCounted {
  explicit ur_kernel_handle_t_(ur_program_handle_t Program) : Program(Program) {
    urProgramRetain(Program);
  }

  ~ur_kernel_handle_t_() { urProgramRelease(Program); }

  // Simplified version of the CUDA adapter's argument implementation
  struct OffloadKernelArguments {
    static constexpr size_t MaxParamBytes = 4096u;
    using args_t = std::array<char, MaxParamBytes>;
    using args_size_t = std::vector<size_t>;
    using args_ptr_t = std::vector<void *>;
    args_t Storage;
    size_t StorageUsed = 0;
    // Argument sizes passed to olLaunchKernel.
    args_size_t ParamSizes;
    // Bytes each argument occupies in Storage. Only differs from ParamSizes
    // for local memory arguments.
    args_size_t StorageSizes;
    args_ptr_t Pointers;
    // Sizes of the local memory arguments added by addLocalOffsetArg, 0 for
    // other arguments.
    args_size_t LocalOffsetArgSizes;

    struct MemObjArg {
      ur_mem_handle_t_ *Mem;
      int Index;
      ur_mem_flags_t AccessFlags;
    };
    std::vector<MemObjArg> MemObjArgs;

    // Add an argument. If it already exists, it is replaced. Gaps are filled
    // with empty arguments.
    void addArg(size_t Index, size_t Size, const void *Arg) {
      setArg(Index, Size, Arg, Size);
    }

    // Add a local memory argument of Size bytes to a Level Zero kernel. The
    // Level Zero plugin hands arguments to the driver in one of two ways:
    // zeCommandListAppendLaunchKernelWithArguments reads the size from the
    // size_t the argument pointer points to, and the zeKernelSetArgumentValue
    // fallback takes the argument size as the size and ignores the value.
    // Store the size in both places so that both work.
    void addLocalArg(size_t Index, size_t Size) {
      setArg(Index, sizeof(Size), &Size, Size);
    }

    // Add a local memory argument of Size bytes to a CUDA or AMDGPU kernel.
    // DPC++ replaces local memory arguments on those targets with 32-bit
    // offsets into the kernel's dynamic shared memory. The offset depends on
    // the other local memory arguments, so layOutLocalOffsetArgs sets it
    // before the launch.
    void addLocalOffsetArg(size_t Index, size_t Size) {
      uint32_t Offset = 0;
      setArg(Index, sizeof(Offset), &Offset, sizeof(Offset));
      LocalOffsetArgSizes.resize(
          std::max(LocalOffsetArgSizes.size(), Index + 1));
      LocalOffsetArgSizes[Index] = Size;
    }

    // Place the arguments added by addLocalOffsetArg in the dynamic shared
    // memory, after BaseSize bytes of work-group memory, and store their
    // offsets. Like the CUDA and HIP adapters, align each argument to its size,
    // up to 128 bytes. Returns the size of the dynamic shared memory.
    size_t layOutLocalOffsetArgs(size_t BaseSize) {
      size_t Offset = BaseSize;
      for (size_t Index = 0; Index < LocalOffsetArgSizes.size(); Index++) {
        size_t Size = LocalOffsetArgSizes[Index];
        if (Size == 0)
          continue;
        size_t Alignment = std::min<size_t>(Size, 128);
        Offset = (Offset + Alignment - 1) / Alignment * Alignment;
        uint32_t ArgValue = static_cast<uint32_t>(Offset);
        std::memcpy(Pointers[Index], &ArgValue, sizeof(ArgValue));
        Offset += Size;
      }
      return Offset;
    }

    void addMemObjArg(int Index, ur_mem_handle_t hMem, ur_mem_flags_t Flags) {
      // Handle zero-sized buffers
      if (hMem == nullptr) {
        addArg(Index, 0, nullptr);
        return;
      }

      // If a memobj is already set at this index, update the entry rather
      // than adding a duplicate one
      for (auto &Arg : MemObjArgs) {
        if (Arg.Index == Index) {
          Arg = MemObjArg{hMem, Index, Flags};
          return;
        }
      }
      MemObjArgs.push_back(MemObjArg{hMem, Index, Flags});

      auto Ptr = std::get<BufferMem>(hMem->Mem).Ptr;
      addArg(Index, sizeof(void *), &Ptr);
    }

    const args_ptr_t &getPointers() const noexcept { return Pointers; }

    const char *getStorage() const noexcept { return Storage.data(); }

    size_t getStorageSize() const noexcept {
      return std::accumulate(std::begin(StorageSizes), std::end(StorageSizes),
                             size_t{0});
    }

  private:
    // Store StorageSize bytes from Arg as argument Index, and report its size
    // to liboffload as ParamSize.
    void setArg(size_t Index, size_t StorageSize, const void *Arg,
                size_t ParamSize) {
      if (Index + 1 > Pointers.size()) {
        Pointers.resize(Index + 1);
        ParamSizes.resize(Index + 1);
        StorageSizes.resize(Index + 1);
      }
      // Calculate the insertion point in the array.
      size_t InsertPos =
          std::accumulate(std::begin(StorageSizes),
                          std::begin(StorageSizes) + Index, size_t{0});
      // Validate bounds before memcpy to prevent heap buffer overflow
      // Check for integer overflow: validate Size first to avoid underflow
      if (StorageSize > MaxParamBytes ||
          InsertPos > MaxParamBytes - StorageSize) {
        throw UR_RESULT_ERROR_OUT_OF_RESOURCES;
      }
      StorageSizes[Index] = StorageSize;
      ParamSizes[Index] = ParamSize;
      if (Index < LocalOffsetArgSizes.size())
        LocalOffsetArgSizes[Index] = 0;
      // Update the stored value for the argument.
      std::memcpy(&Storage[InsertPos], Arg, StorageSize);
      Pointers[Index] = &Storage[InsertPos];
    }
  };

  ol_symbol_handle_t OffloadKernel = nullptr;
  ur_program_handle_t Program;
  OffloadKernelArguments Args{};
  std::string Name;
};
