//===-- gen/mlir/declarations.cpp -----------------------------------------===//
//
//                         LDC – the LLVM D compiler
//
// This file is distributed under the BSD-style LDC license. See the LICENSE
// file for details.
//
//===----------------------------------------------------------------------===//
//
// Walks a module's symbols and dispatches to the per-declaration generators.
//
//===----------------------------------------------------------------------===//

#if LDC_MLIR_ENABLED

#include "dmd/attrib.h"
#include "dmd/declaration.h"
#include "dmd/dsymbol.h"
#include "dmd/errors.h"
#include "dmd/globals.h"
#include "dmd/import.h"
#include "dmd/module.h"
#include "dmd/visitor.h"
#include "gen/logger.h"
#include "gen/mlir/irgen.h"
#include "mlir/IR/Verifier.h"

using namespace dmd;

namespace ldc {

namespace {

class ToMLIRDeclarationVisitor : public Visitor {
  MLIRGen &gen;

public:
  explicit ToMLIRDeclarationVisitor(MLIRGen &gen) : gen(gen) {}
  using Visitor::visit;

  void visit(Dsymbol *s) override {
    error(s->loc, "declaration `%s` is not supported by the MLIR backend yet",
          s->toChars());
  }

  void visit(Import *) override {}

  void visit(AttribDeclaration *ad) override {
    if (Dsymbols *members = include(ad, nullptr)) {
      for (Dsymbol *s : *members) {
        s->accept(this);
      }
    }
  }

  void visit(FuncDeclaration *fd) override {
    // Function aliases don't contribute new symbols, and bodiless declarations
    // are emitted on demand when they are called
    if (!fd->skipCodegen() && !fd->isFuncAliasDeclaration() && fd->fbody) {
      gen.genFunction(fd);
    }
  }
};

} // anonymous namespace

////////////////////////////////////////////////////////////////////////////////

mlir::OwningOpRef<mlir::ModuleOp> MLIRGen::genModule(Module *m) {
  IF_LOG Logger::println("MLIRGen::genModule(%s)", m->toPrettyChars());
  LOG_SCOPE

  mlir::OwningOpRef<mlir::ModuleOp> owningModule =
      mlir::ModuleOp::create(loc(m->loc));
  module = *owningModule;

  ToMLIRDeclarationVisitor visitor(*this);
  for (Dsymbol *s : *m->members) {
    s->accept(&visitor);
  }

  if (global.errors)
    return nullptr;

  if (mlir::failed(mlir::verify(module))) {
    error(m->loc, "generated MLIR for module `%s` failed verification",
          m->toPrettyChars());
    return nullptr;
  }

  return owningModule;
}

} // namespace ldc

#endif // LDC_MLIR_ENABLED
