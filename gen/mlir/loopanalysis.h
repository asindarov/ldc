//===-- gen/mlir/loopanalysis.h - counting loop detection -------*- C++ -*-===//
//
//                         LDC – the LLVM D compiler
//
// This file is distributed under the BSD-style LDC license. See the LICENSE
// file for details.
//
//===----------------------------------------------------------------------===//
//
// Recognises `for` loops that `scf.for` can express. Pure AST analysis.
//
//===----------------------------------------------------------------------===//

#pragma once

#if LDC_MLIR_ENABLED

#include <cstdint>

class Expression;
class ForStatement;
class VarDeclaration;

namespace ldc {

/// A `for` loop of the form `for (; var < bound; var += step)` with a signed
/// integer `var` that the body never writes
struct CountingLoop {
  VarDeclaration *var = nullptr;
  Expression *bound = nullptr;
  int64_t step = 0;
};

/// Returns true and fills `out` if `s` is a counting loop
bool matchCountingLoop(ForStatement *s, CountingLoop &out);

} // namespace ldc

#endif // LDC_MLIR_ENABLED
