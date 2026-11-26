//===-- gen/mlir/irgen.cpp ------------------------------------------------===//
//
//                         LDC – the LLVM D compiler
//
// This file is distributed under the BSD-style LDC license. See the LICENSE
// file for details.
//
//===----------------------------------------------------------------------===//

#if LDC_MLIR_ENABLED

#include "gen/mlir/irgen.h"

#include "dmd/globals.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/OpDefinition.h"

#include <iterator>

namespace ldc {

MLIRGen::MLIRGen(mlir::MLIRContext &context)
    : context(context), builder(&context) {
  context.loadDialect<mlir::func::FuncDialect, mlir::arith::ArithDialect,
                      mlir::memref::MemRefDialect, mlir::scf::SCFDialect>();
}

mlir::Value MLIRGen::createAlloca(mlir::Type elemType, mlir::Location loc) {
  // Keep all allocas together att he top of the entry block, in declaration
  // order
  mlir::OpBuilder::InsertionGuard guard(builder);

  if (lastAlloca) {
    builder.setInsertionPointAfter(lastAlloca);
  } else {
    builder.setInsertionPointToStart(entryBlock);
  }

  auto alloca = builder.create<mlir::memref::AllocaOp>(
      loc, mlir::MemRefType::get({}, elemType));

  lastAlloca = alloca;

  return alloca;
}

mlir::Location MLIRGen::loc(const Loc &l) {
  const char *filename = l.filename();
  return mlir::FileLineColLoc::get(&context, filename ? filename : "",
                                   l.linnum(), l.charnum());
}

/// Returns true if the operation right before the builder's insertion point
/// is a terminator (e.g `func.return`, `cf.br`), nothing may be emitted at
/// this point any more.
/// This deliberately looks at the insertion point and not at the end
/// of the block. For instance, a region such as the body of `scf.if` already
/// contains its `scf.yield` before we emit anything, and that yield sits
/// *after* the insertion point, so it must not count as "already terminated".
bool MLIRGen::isTerminated() {
  mlir::Block *block = builder.getInsertionBlock();
  mlir::Block::iterator point = builder.getInsertionPoint();

  if (point == block->begin())
    return false;

  return std::prev(point)->hasTrait<mlir::OpTrait::IsTerminator>();
}

} // namespace ldc

#endif // LDC_MLIR_ENABLED
