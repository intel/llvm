// Copyright (C) Codeplay Software Limited
//
// Licensed under the Apache License, Version 2.0 (the "License") with LLVM
// Exceptions; you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://github.com/uxlfoundation/oneapi-construction-kit/blob/main/LICENSE.txt
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
// WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
// License for the specific language governing permissions and limitations
// under the License.
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef MULTI_LLVM_MULTI_INSTRUCTIONS_H_INCLUDED
#define MULTI_LLVM_MULTI_INSTRUCTIONS_H_INCLUDED

#include <llvm/IR/Instructions.h>

#include <optional>

namespace multi_llvm {

namespace detail {

#define BINOPS()                                                               \
  BINOP(Xchg, "xchg")                                                          \
  BINOP(Add, "add")                                                            \
  BINOP(Sub, "sub")                                                            \
  BINOP(And, "and")                                                            \
  BINOP(Nand, "nand")                                                          \
  BINOP(Or, "or")                                                              \
  BINOP(Xor, "xor")                                                            \
  BINOP(Max, "max")                                                            \
  BINOP(Min, "min")                                                            \
  BINOP(UMax, "umax")                                                          \
  BINOP(UMin, "umin")                                                          \
  BINOP(FAdd, "fadd")                                                          \
  BINOP(FSub, "fsub")                                                          \
  BINOP(FMax, "fmax")                                                          \
  BINOP(FMin, "fmin")                                                          \
  BINOP(FMaximum, "fmaximum")                                                  \
  BINOP(FMinimum, "fminimum")                                                  \
  BINOP(FMaximumNum, "fmaximumnum")                                            \
  BINOP(FMinimumNum, "fminimumnum")                                            \
  BINOP(UIncWrap, "uincwrap")                                                  \
  BINOP(UDecWrap, "udecwrap")                                                  \
  BINOP(USubCond, "usubcond")                                                  \
  BINOP(USubSat, "usubsat")

inline std::optional<llvm::AtomicRMWInst::BinOp>
consume_front_with_underscore(llvm::StringRef &String) {
#define BINOP(BINOP, STR)                                                      \
  if (String.consume_front(STR "_")) {                                         \
    return llvm::AtomicRMWInst::BINOP;                                         \
  }
  BINOPS()
#undef BINOP
  return std::nullopt;
}

inline llvm::StringRef to_string(llvm::AtomicRMWInst::BinOp BinOp) {
  switch (BinOp) {
#define BINOP(BINOP, STR)                                                      \
  case llvm::AtomicRMWInst::BINOP:                                             \
    return STR;
    BINOPS()
#undef BINOP
  case llvm::AtomicRMWInst::BAD_BINOP:
    break;
  }
  llvm_unreachable("Unexpected BinOp");
}

#undef BINOPS

} // namespace detail

static std::optional<llvm::AtomicRMWInst::BinOp>
consume_binop_with_underscore(llvm::StringRef &String) {
  return multi_llvm::detail::consume_front_with_underscore(String);
}

static llvm::StringRef to_string(llvm::AtomicRMWInst::BinOp BinOp) {
  return multi_llvm::detail::to_string(BinOp);
}

} // namespace multi_llvm

#endif // MULTI_LLVM_MULTI_INSTRUCTIONS_H_INCLUDED
