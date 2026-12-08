//===-- gen/mlir/statements.cpp -------------------------------------------===//
//
//                         LDC – the LLVM D compiler
//
// This file is distributed under the BSD-style LDC license. See the LICENSE
// file for details.
//
//===----------------------------------------------------------------------===//
//
// Generates MLIR for D statements: blocks, `if`/`else` as `scf.if`, loops as
// `scf.for` or `scf.while`, and `return`.
//
//===----------------------------------------------------------------------===//

#include "gen/mlir/loopanalysis.h"
#include <mlir/Dialect/MemRef/IR/MemRef.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/ValueRange.h>
#if LDC_MLIR_ENABLED

#include "dmd/errors.h"
#include "dmd/expression.h"
#include "dmd/mtype.h"
#include "dmd/statement.h"
#include "dmd/visitor.h"
#include "gen/mlir/irgen.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Casting.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

using namespace dmd;

namespace ldc {

namespace {

class ToMLIRStatementVisitor : public Visitor {
  MLIRGen &gen;

public:
  explicit ToMLIRStatementVisitor(MLIRGen &gen) : gen(gen) {}
  using Visitor::visit;

  void visit(Statement *s) override {
    error(s->loc, "this statement is not supported by the MLIR backend yet");
  }

  void visit(CompoundStatement *s) override {
    if (!s->statements)
      return;

    for (Statement *stmt : *s->statements) {
      if (!stmt) {
        continue;
      }

      // Statements after a `return` are unreachable; `func.return` must be
      // the last operation of its block
      if (gen.isTerminated()) {
        break;
      }

      stmt->accept(this);
    }
  }

  void visit(IfStatement *s) override {
    mlir::Value condition = gen.genCondition(s->condition);

    if (!condition) {
      return;
    }

    mlir::Location loc = gen.loc(s->condition->loc);

    auto ifOp = gen.builder.create<mlir::scf::IfOp>(
        loc, condition, /* withElseRegion= */ s->elsebody != nullptr);

    {
      mlir::OpBuilder::InsertionGuard guard(gen.builder);
      gen.builder.setInsertionPointToStart(ifOp.thenBlock());
      gen.genStatement(s->ifbody);
    }

    if (s->elsebody != nullptr) {
      mlir::OpBuilder::InsertionGuard guard(gen.builder);
      gen.builder.setInsertionPointToStart(ifOp.elseBlock());
      gen.genStatement(s->elsebody);
    }
  }

  // statement form: for(int i = 0; i < n; i ++)
  void visit(ForStatement *s) override {
    // generate statement: int i = 0
    if (s->_init) {
      gen.genStatement(s->_init);
    }

    CountingLoop countingLoopAnalysis;
    if (matchCountingLoop(s, countingLoopAnalysis)) {
      emitCountingLoop(s, countingLoopAnalysis);
    } else {
      emitWhileLoop(s);
    }
  }

  // scf.while : () -> () {
  //  %c = ... compute condition ...
  //   scf.condition(%c)
  // } do {
  //    ... body ...
  //    ... increment ...
  //    scf.yield
  //  }
  // Fallback for any `for` the counting-loop matcher rejects, including
  // `while (c)`, which the frontend rewrites to `for (; c;)`.
  void emitWhileLoop(ForStatement *s) {
    mlir::Location loc = gen.loc(s->loc);

    auto whileOp = gen.builder.create<mlir::scf::WhileOp>(
        loc, /* resultTypes= */ mlir::TypeRange{},
        /* operands= */ mlir::ValueRange{});

    // "before" region that evaluate the condition, then scf.condition
    {
      mlir::OpBuilder::InsertionGuard guard(gen.builder);
      gen.builder.createBlock(&whileOp.getBefore());

      mlir::Value cond;
      if (s->condition) {
        cond = gen.genCondition(s->condition);
        if (!cond) {
          return;
        }
      } else {
        // `for (;;)`: loop forever
        cond = gen.builder.create<mlir::arith::ConstantOp>(
            loc, gen.builder.getBoolAttr(true));
      }

      gen.builder.create<mlir::scf::ConditionOp>(loc, cond, mlir::ValueRange{});
    }

    // "after" region: body, increment, scf.yield
    {
      mlir::OpBuilder::InsertionGuard guard(gen.builder);
      gen.builder.createBlock(&whileOp.getAfter());

      if (s->_body) {
        gen.genStatement(s->_body);
      }
      if (s->increment) {
        gen.genExpression(s->increment);
      }

      gen.builder.create<mlir::scf::YieldOp>(gen.loc(s->endloc));
    }
  }

  void emitCountingLoop(ForStatement *s, const CountingLoop &cl) {
    mlir::Location loc = gen.loc(s->loc);

    mlir::Value slot = gen.locals.lookup(cl.var);
    mlir::Value lb = gen.builder.create<mlir::memref::LoadOp>(loc, slot);
    mlir::Value ub = gen.genExpression(cl.bound);

    if (!ub) {
      return;
    }

    mlir::Value step = gen.builder.create<mlir::arith::ConstantOp>(
        loc, gen.builder.getIntegerAttr(lb.getType(), cl.step));

    auto forOp = gen.builder.create<mlir::scf::ForOp>(loc, lb, ub, step,
                                                      mlir::ValueRange{lb});

    {
      mlir::OpBuilder::InsertionGuard guard(gen.builder);
      gen.builder.setInsertionPointToEnd(forOp.getBody());

      mlir::Value iv = forOp.getInductionVar();
      gen.builder.create<mlir::memref::StoreOp>(loc, iv, slot);

      gen.genStatement(s->_body);

      mlir::Value next = gen.builder.create<mlir::arith::AddIOp>(loc, iv, step);

      gen.builder.create<mlir::scf::YieldOp>(gen.loc(s->endloc), next);
    }

    gen.builder.create<mlir::memref::StoreOp>(loc, forOp->getResult(0), slot);
  }

  // scf.while : () -> () {
  //    ... body ...
  //     %c = ... condition ...
  //     scf.condition(%c)
  //   } do {
  //     scf.yield
  //   }
  // statement form: do { body } while (cond);
  void visit(DoStatement *s) override {
    mlir::Location loc = gen.loc(s->loc);

    auto whileOp = gen.builder.create<mlir::scf::WhileOp>(
        loc, /* resultTypes= */ mlir::TypeRange{},
        /* operands= */ mlir::ValueRange{});

    // "before" region: body first, then the condition
    {
      mlir::OpBuilder::InsertionGuard guard(gen.builder);
      gen.builder.createBlock(&whileOp.getBefore());

      if (s->_body) {
        gen.genStatement(s->_body);
      }

      mlir::Value cond = gen.genCondition(s->condition);
      if (!cond) {
        return;
      }

      gen.builder.create<mlir::scf::ConditionOp>(gen.loc(s->condition->loc),
                                                 cond, mlir::ValueRange{});
    }

    // "after" region: nothing to do, loop back
    {
      mlir::OpBuilder::InsertionGuard guard(gen.builder);
      gen.builder.createBlock(&whileOp.getAfter());
      gen.builder.create<mlir::scf::YieldOp>(gen.loc(s->endloc));
    }
  }

  void visit(ScopeStatement *s) override {
    if (s->statement) {
      s->statement->accept(this);
    }
  }

  void visit(ExpStatement *s) override {
    if (s->exp) {
      gen.genExpression(s->exp);
    }
  }

  void visit(ReturnStatement *s) override {
    if (!llvm::isa<mlir::func::FuncOp>(
            gen.builder.getInsertionBlock()->getParentOp())) {
      error(s->loc, "`return` inside `if` or a loop is not supported by the "
                    "MLIR backend yet");
      return;
    }

    llvm::SmallVector<mlir::Value, 1> operands;

    if (s->exp) {
      assert(s->exp->type->toBasetype()->ty != TY::Tvoid);

      mlir::Value value = gen.genExpression(s->exp);

      if (!value) {
        return;
      }
      operands.push_back(value);
    }

    gen.builder.create<mlir::func::ReturnOp>(gen.loc(s->loc), operands);
  }
};

} // anonymous namespace

////////////////////////////////////////////////////////////////////////////////

void MLIRGen::genStatement(Statement *stmt) {
  ToMLIRStatementVisitor visitor(*this);
  stmt->accept(&visitor);
}

} // namespace ldc

#endif // LDC_MLIR_ENABLED
