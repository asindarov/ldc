//===-- gen/mlir/irgen.h - D AST to MLIR generation -------------*- C++ -*-===//
//
//                         LDC – the LLVM D compiler
//
// This file is distributed under the BSD-style LDC license. See the LICENSE
// file for details.
//
//===----------------------------------------------------------------------===//
//
// Entry point of the MLIR backend. `MLIRGen` holds the state shared by the
// per-file generators (declarations.cpp, functions.cpp, statements.cpp,
// toir.cpp), which implement its `gen*` methods.
//
//===----------------------------------------------------------------------===//

#pragma once

#if LDC_MLIR_ENABLED

#include "llvm/ADT/DenseMap.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Value.h"

class Expression;
class FuncDeclaration;
class Module;
class Statement;
class VarDeclaration;
struct Loc;

namespace ldc {

class MLIRGen {
public:
  explicit MLIRGen(mlir::MLIRContext &context);

  mlir::MLIRContext &context;
  mlir::OpBuilder builder;

  /// Stack slots of parameters and local variables
  llvm::DenseMap<VarDeclaration *, mlir::Value> locals;

  /// Returns the storage an lvalue denotes
  mlir::Value genLValue(Expression *expr);

  /// Allocates stack slot at the top of the current entry block
  mlir::Value createAlloca(mlir::Type elemType, mlir::Location loc);

  /// Returns the value of an expression converted to `i1`, as `if` and loop
  /// conditions need it
  mlir::Value genCondition(Expression *expr);

  /// Returns true if a terminator was just emitted at the insertion point
  bool isTerminated();

  /// Generates MLIR for the whole module. Returns null (after emitting errors)
  /// if anything in the module is not supported yet
  mlir::OwningOpRef<mlir::ModuleOp> genModule(Module *m);

  /// Generates the `func.func` definition for a function with a body.
  void genFunction(FuncDeclaration *fd);

  /// Returns the `func.func` for `fd`, creating a bodiless declaration if it
  /// has not been seen yet (e.g. a forward reference or an external function).
  /// Returns null (after emitting an error) if `fd` is not supported.
  mlir::func::FuncOp getOrDeclareFunction(FuncDeclaration *fd, const Loc &loc);

  /// Returns the value of an expression, or null if an error was emitted or
  /// the expression has type `void`.
  mlir::Value genExpression(Expression *expr);

  void genStatement(Statement *stmt);

  mlir::Location loc(const Loc &l);

private:
  mlir::ModuleOp module;
  mlir::Block *entryBlock = nullptr;
  mlir::Operation *lastAlloca = nullptr;
};

} // namespace ldc

#endif // LDC_MLIR_ENABLED
