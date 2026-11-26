//===-- gen/mlir/binops.h - arith op selection ------------------*- C++ -*-===//
//
//                         LDC – the LLVM D compiler
//
// This file is distributed under the BSD-style LDC license. See the LICENSE
// file for details.
//
//===----------------------------------------------------------------------===//
//
// Picks the `arith` operation for a D binary operator from the D operand type:
// MLIR integers are signless, so signedness and float-ness come from D.
//
//===----------------------------------------------------------------------===//

#pragma once

#if LDC_MLIR_ENABLED

#include "gen/mlir/types.h"
#include "mlir/IR/Builders.h"

#include <type_traits>

class Type;

namespace ldc {

/// Emits `SignedOp`, `UnsignedOp` or `FloatOp` on `lhs` and `rhs` depending
/// on `opType`. `FloatOp` may be `void` for operators that have no float form
template <typename SignedOp, typename UnsignedOp = SignedOp,
          typename FloatOp = void>
mlir::Value emitBinOp(mlir::OpBuilder &builder, Type *opType, mlir::Value lhs,
                      mlir::Value rhs, mlir::Location loc) {
  if constexpr (!std::is_void_v<FloatOp>) {
    if (isFloat(opType)) {
      return builder.create<FloatOp>(loc, lhs, rhs);
    }
  }

  // not float
  if (isUnsignedInteger(opType)) {
    return builder.create<UnsignedOp>(loc, lhs, rhs);
  }

  return builder.create<SignedOp>(loc, lhs, rhs);
}

} // namespace ldc

#endif // LDC_MLIR_ENABLED
