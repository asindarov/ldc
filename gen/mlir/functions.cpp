//===-- gen/mlir/functions.cpp --------------------------------------------===//
//
//                         LDC – the LLVM D compiler
//
// This file is distributed under the BSD-style LDC license. See the LICENSE
// file for details.
//
//===----------------------------------------------------------------------===//
//
// Declares and defines `func.func` operations for D functions.
//
//===----------------------------------------------------------------------===//

#if LDC_MLIR_ENABLED

#include "dmd/declaration.h"
#include "dmd/errors.h"
#include "dmd/globals.h"
#include "dmd/mangle.h"
#include "dmd/mtype.h"
#include "gen/logger.h"
#include "gen/mlir/irgen.h"
#include "gen/mlir/types.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"

using namespace dmd;

namespace ldc {

mlir::func::FuncOp MLIRGen::getOrDeclareFunction(FuncDeclaration *fd,
                                                 const Loc &dloc) {
  TypeFunction *tf = fd->type->isTypeFunction();

  if (tf->parameterList.varargs != VARARGnone) {
    error(dloc, "variadic functions are not supported by the MLIR backend yet");
    return {};
  }

  const char *name = mangleExact(fd);
  if (auto func = module.lookupSymbol<mlir::func::FuncOp>(name))
    return func;

  llvm::SmallVector<mlir::Type, 4> argTypes;
  for (size_t i = 0, n = tf->parameterList.length(); i < n; i++) {
    Parameter *p = tf->parameterList[i];

    if (p->storageClass & (STCref | STCout | STClazy)) {
      error(dloc, "`ref`, `out` and `lazy` parameters are not supported by "
                  "the MLIR backend yet");
      return {};
    }

    mlir::Type type = toMLIRType(context, p->type, dloc);
    if (!type)
      return {};
    argTypes.push_back(type);
  }

  llvm::SmallVector<mlir::Type, 1> resultTypes;
  if (tf->next->toBasetype()->ty != TY::Tvoid) {
    mlir::Type type = toMLIRType(context, tf->next, dloc);
    if (!type)
      return {};
    resultTypes.push_back(type);
  }

  // This may be called in the middle of generating another function's body,
  // the builder is positioned inside that body, but the declaration must live
  // at the module level. So move the insertion point to the end of the module
  // and let the guard put it back when we return
  // so the caller can carry on exactly where it left off
  mlir::OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToEnd(module.getBody());

  auto func = builder.create<mlir::func::FuncOp>(
      loc(fd->loc), name, builder.getFunctionType(argTypes, resultTypes));

  // The MLIR verifier requires bodiless declarations to be private.
  // `genFunction` makes the symbol public again when it adds the body.
  func.setPrivate();
  return func;
}

void MLIRGen::genFunction(FuncDeclaration *fd) {
  IF_LOG Logger::println("MLIRGen::genFunction(%s)", fd->toPrettyChars());
  LOG_SCOPE

  mlir::func::FuncOp func = getOrDeclareFunction(fd, fd->loc);
  if (!func)
    return;

  assert(func.isDeclaration() && "function defined twice");

  func.setPublic();

  entryBlock = func.addEntryBlock();
  builder.setInsertionPointToStart(entryBlock);
  lastAlloca = nullptr;

  locals.clear();

  if (fd->parameters) {
    for (size_t i = 0; i < fd->parameters->length; i++) {
      VarDeclaration *vd = (*fd->parameters)[i];
      mlir::Value arg = entryBlock->getArgument(i);
      mlir::Location location = loc(vd->loc);
      mlir::Value storage = createAlloca(arg.getType(), location);
      builder.create<mlir::memref::StoreOp>(location, arg, storage);
      locals[vd] = storage;
    }
  }

  genStatement(fd->fbody);

  if (!isTerminated() && func.getNumResults() == 0) {
    builder.create<mlir::func::ReturnOp>(loc(fd->endloc));
  }
}

} // namespace ldc

#endif // LDC_MLIR_ENABLED
