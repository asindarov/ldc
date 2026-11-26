//===-- gen/mlir/helpers.cpp ----------------------------------------------===//
//
//                         LDC – the LLVM D compiler
//
// This file is distributed under the BSD-style LDC license. See the LICENSE
// file for details.
//
//===----------------------------------------------------------------------===//

#if LDC_MLIR_ENABLED

#include "gen/mlir/helpers.h"

#include "dmd/declaration.h"
#include "dmd/expression.h"

namespace ldc {

Expression *skipOverCasts(Expression *e) {
  while (auto ce = e->isCastExp())
    e = ce->e1;
  return e;
}

VarDeclaration *asVarDeclaration(Expression *e) {
  if (auto ve = e->isVarExp()) {
    return ve->var->isVarDeclaration();
  }

  return nullptr;
}

} // namespace ldc

#endif // LDC_MLIR_ENABLED
