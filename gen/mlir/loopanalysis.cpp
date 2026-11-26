//===-- gen/mlir/loopanalysis.cpp -----------------------------------------===//
//
//                         LDC – the LLVM D compiler
//
// This file is distributed under the BSD-style LDC license. See the LICENSE
// file for details.
//
//===----------------------------------------------------------------------===//

#include "gen/mlir/types.h"
#include <cstdint>
#if LDC_MLIR_ENABLED

#include "gen/mlir/loopanalysis.h"

#include "dmd/declaration.h"
#include "dmd/expression.h"
#include "dmd/init.h"
#include "dmd/statement.h"
#include "dmd/visitor.h"
#include "gen/mlir/helpers.h"
#include "llvm/ADT/SmallPtrSet.h"

using namespace dmd;

namespace ldc {

namespace {

// Loop body scanner helps us to answer if the loop body changes
// the iteration space of the current loop it is scanning
class LoopBodyScanner : public Visitor {
  llvm::SmallPtrSet<VarDeclaration *, 2> &_frozen;

  bool writes(Expression *target) {
    VarDeclaration *vd = asVarDeclaration(target);
    return vd && _frozen.count(vd);
  }

public:
  bool ok = true;

  explicit LoopBodyScanner(llvm::SmallPtrSet<VarDeclaration *, 2> &frozen)
      : _frozen(frozen) {}

  using Visitor::visit;

  // Statements
  void visit(Statement *) override { ok = false; }

  void visit(CompoundStatement *s) override {
    if (s->statements) {
      for (Statement *stmt : *s->statements) {
        if (stmt && ok) {
          stmt->accept(this);
        }
      }
    }
  }

  void visit(ScopeStatement *s) override {
    if (s->statement) {
      s->statement->accept(this);
    }
  }
  void visit(ExpStatement *s) override {
    if (s->exp) {
      s->exp->accept(this);
    }
  }
  void visit(IfStatement *s) override {
    s->condition->accept(this);
    s->ifbody->accept(this);
    if (s->elsebody) {
      s->elsebody->accept(this);
    }
  }
  void visit(ForStatement *s) override {
    if (s->_init) {
      s->_init->accept(this);
    }
    if (s->condition) {
      s->condition->accept(this);
    }
    if (s->increment) {
      s->increment->accept(this);
    }
    s->_body->accept(this);
  }

  void visit(DoStatement *s) override {
    s->_body->accept(this);
    s->condition->accept(this);
  }

  // Expressions. Leaves are fine, unknown kinds fail
  void visit(Expression *) override { ok = false; }
  void visit(IntegerExp *) override {}
  void visit(RealExp *) override {}
  void visit(VarExp *) override {}
  void visit(UnaExp *e) override { e->e1->accept(this); }
  void visit(BinExp *e) override {
    e->e1->accept(this);
    e->e2->accept(this);
  }
  void visit(CondExp *e) override {
    e->econd->accept(this);
    e->e1->accept(this);
    e->e2->accept(this);
  }
  void visit(CallExp *e) override {
    e->e1->accept(this);
    if (e->arguments) {
      for (Expression *arg : *e->arguments) {
        arg->accept(this);
      }
    }
  }

  void visit(DeclarationExp *e) override {
    if (auto vd = e->declaration->isVarDeclaration()) {
      if (vd->_init) {
        if (auto ei = vd->_init->isExpInitializer()) {
          ei->exp->accept(this);
        }
      }
    }
  }
  // Writes
  void visit(AssignExp *e) override {
    // if it writes to the frozen bound `var`s,
    // loop analysis should mark the loop as not counting
    if (writes(e->e1)) {
      ok = false;
    } else {
      visit(static_cast<BinExp *>(e));
    }
  }
  void visit(BinAssignExp *e) override {
    if (writes(skipOverCasts(e->e1))) {
      ok = false;
    } else {
      visit(static_cast<BinExp *>(e));
    }
  }
  void visit(PostExp *e) override {
    if (writes(e->e1)) {
      ok = false;
    } else {
      e->e1->accept(this);
    }
  }
  void visit(PreExp *e) override {
    if (writes(e->e1)) {
      ok = false;
    } else {
      e->e1->accept(this);
    }
  }
  void visit(AddrExp *e) override {
    if (writes(e->e1)) {
      ok = false;
    } else {
      e->e1->accept(this);
    }
  }
};

} // anonymous namespace

bool matchCountingLoop(ForStatement *s, CountingLoop &out) {
  // shape is for(;;)
  if (!s->condition || !s->increment)
    return false;

  // the condition shape is not `var < bound`
  auto cmp = s->condition->isBinExp();
  if (!cmp || cmp->op != EXP::lessThan) {
    return false;
  }

  VarDeclaration *var = asVarDeclaration(cmp->e1);
  if (!var || !isInteger(var->type) || isUnsignedInteger(var->type)) {
    return false;
  }
  if (!cmp->e2->isIntegerExp() && !asVarDeclaration(cmp->e2)) {
    return false;
  }
  if (!cmp->e2->type->equals(var->type)) {
    return false;
  }

  // `var++` or `var += c`
  int64_t step = 0;
  if (auto post = s->increment->isPostExp()) {
    if (post->op != EXP::plusPlus || asVarDeclaration(post->e1) != var) {
      return false;
    }
    step = 1;
  } else if (auto ba = s->increment->isBinAssignExp()) {
    auto c = ba->e2->isIntegerExp();
    if (ba->op != EXP::addAssign || asVarDeclaration(ba->e1) != var || !c) {
      return false;
    }
    step = static_cast<int64_t>(c->getInteger());
    if (step <= 0) {
      return false;
    }
  } else {
    return false;
  }

  // The body must not write `var` or the bound variable
  llvm::SmallPtrSet<VarDeclaration *, 2> frozen;
  frozen.insert(var);
  if (auto bv = asVarDeclaration(cmp->e2)) {
    frozen.insert(bv);
  }
  LoopBodyScanner scanner(frozen);
  s->_body->accept(&scanner);
  if (!scanner.ok) {
    return false;
  }

  out.var = var;
  out.bound = cmp->e2;
  out.step = step;
  return true;
}

} // namespace ldc

#endif // LDC_MLIR_ENABLED
