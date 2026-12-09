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
#include <array>
#include <cstddef>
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
    alignas(std::max_align_t) args_t Storage;
    size_t StorageUsed = 0;
    // Argument sizes passed to olLaunchKernel.
    args_size_t ParamSizes;
    // Bytes each argument occupies in Storage.
    args_size_t StorageSizes;
    args_ptr_t Pointers;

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

    // Add a local memory argument of Size bytes. The argument may be passed to
    // either zeCommandListAppendLaunchKernelWithArguments, which dereferences
    // the argument pointer to get the size, or to zeKernelSetArgumentValue,
    // which interprets the argument size as the size of the local memory.
    // Storing the size in both places therefore works for both cases.
    void addLocalArg(size_t Index, size_t Size) {
      setArg(Index, sizeof(Size), &Size, Size);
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
    // Store Size bytes from Arg as argument Index, and report its size to
    // liboffload as ParamSize.
    void setArg(size_t Index, size_t Size, const void *Arg, size_t ParamSize) {
      if (Size > MaxParamBytes) {
        // Bad input such as setArg(idx,-1,...) could overflow the StorageSize
        // calculation.
        throw UR_RESULT_ERROR_OUT_OF_RESOURCES;
      }

      if (Index + 1 > Pointers.size()) {
        Pointers.resize(Index + 1);
        ParamSizes.resize(Index + 1);
        StorageSizes.resize(Index + 1);
      }

      // Pad the argument size to a multiple of sizeof(size_t).
      // L0 driver may cast Arg to void* or size_t directly, so this
      // ensures alignment to avoid UB.
      const size_t StorageSize =
          (Size + sizeof(size_t) - 1) / sizeof(size_t) * sizeof(size_t);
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
      // Update the stored value for the argument.
      std::memcpy(&Storage[InsertPos], Arg, Size);
      Pointers[Index] = &Storage[InsertPos];
    }
  };

  ol_symbol_handle_t OffloadKernel = nullptr;
  ur_program_handle_t Program;
  OffloadKernelArguments Args{};
  std::string Name;
};
