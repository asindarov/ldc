//===-- gen/mlir/helpers.h - small AST helpers ------------------*- C++ -*-===//
//
//                         LDC – the LLVM D compiler
//
// This file is distributed under the BSD-style LDC license. See the LICENSE
// file for details.
//
//===----------------------------------------------------------------------===//
//
// Small AST utilities shared by the MLIR backend's visitors.
//
//===----------------------------------------------------------------------===//

#pragma once

#if LDC_MLIR_ENABLED

class Expression;
class VarDeclaration;

namespace ldc {

/// Returns the expression below any number of `CastExp`s, e.g. the `c` in
/// `cast(int)c`
Expression *skipOverCasts(Expression *e);

/// Returns the variable an expression names directly, or null if it is not a
/// `VarExp` of a `VarDeclaration`
VarDeclaration *asVarDeclaration(Expression *e);

} // namespace ldc

#endif // LDC_MLIR_ENABLED
