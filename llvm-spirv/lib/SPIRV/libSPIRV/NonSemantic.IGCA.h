/*
** Copyright (c) 2026 The Khronos Group Inc.
**
** Permission is hereby granted, free of charge, to any person obtaining a copy
** of this software and/or associated documentation files (the "Materials"),
** to deal in the Materials without restriction, including without limitation
** the rights to use, copy, modify, merge, publish, distribute, sublicense,
** and/or sell copies of the Materials, and to permit persons to whom the
** Materials are furnished to do so, subject to the following conditions:
**
** The above copyright notice and this permission notice shall be included in
** all copies or substantial portions of the Materials.
**
** MODIFICATIONS TO THIS FILE MAY MEAN IT NO LONGER ACCURATELY REFLECTS KHRONOS
** STANDARDS. THE UNMODIFIED, NORMATIVE VERSIONS OF KHRONOS SPECIFICATIONS AND
** HEADER INFORMATION ARE LOCATED AT https://www.khronos.org/registry/
**
** THE MATERIALS ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
** OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
** FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
** THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
** LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
** FROM,OUT OF OR IN CONNECTION WITH THE MATERIALS OR THE USE OR OTHER DEALINGS
** IN THE MATERIALS.
*/

//===- NonSemantic.IGCA.h - NonSemantic.IGCA instruction set --*- C++ -*-===//
//
/// \file
///
/// This file declares the NonSemantic.IGCA extended instruction set, as
/// specified in sycl/doc/design/spirv-extensions/NonSemantic.IGCA.asciidoc
/// (intel/llvm#23979).
//
//===----------------------------------------------------------------------===//

#ifndef SPIRV_LIBSPIRV_NONSEMANTIC_IGCA_H
#define SPIRV_LIBSPIRV_NONSEMANTIC_IGCA_H

#include <cstdint>

namespace NonSemanticIGCA {
enum Instruction { TargetArchitecture = 1 };

// Bits for the optional "Specifiers" operand, as defined by the spec.
// Compute/Render sit at different bit positions than
// llvm::IntelGPU::IGCAFeatureSet's packed form -- don't copy
// IGCATarget::pack() bits directly into Specifiers.
enum Specifiers : uint32_t {
  Exact = 0x1,
  Render = 0x2,
  Compute = 0x4,
};
} // namespace NonSemanticIGCA

#endif // SPIRV_LIBSPIRV_NONSEMANTIC_IGCA_H
