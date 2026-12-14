// Public API for `@aardworx/wombat.shader-passes`.

export { foldConstants, foldExpr, foldStmt } from "./foldConstants.js";
export { dce, dceStmt } from "./dce.js";
export { cse, cseStmt } from "./cse.js";
export { inlinePass, inlineAllAttributed } from "./inline.js";
export type { InlinePolicy } from "./inline.js";
export { reduceUniforms } from "./reduceUniforms.js";
export { instanceUniforms } from "./instanceUniforms.js";
export { pruneCrossStage, pruneVertexInputs } from "./pruneCrossStage.js";
export { composeStages } from "./composeStages.js";
export { linkFragmentOutputs } from "./linkFragmentOutputs.js";
export type { FragmentOutputLayout } from "./linkFragmentOutputs.js";
export { linkCrossStage, paramKey } from "./linkCrossStage.js";
export {
  effectDependencies,
  type OutputDep,
} from "./effectDeps.js";
export { legaliseTypes } from "./legaliseTypes.js";
export type { Target } from "./legaliseTypes.js";
export { liftReturns } from "./liftReturns.js";
export type { LiftReturnsOptions } from "./liftReturns.js";
export { assignLocations } from "./assignLocations.js";
export { legaliseBuiltinInputs } from "./legaliseBuiltinInputs.js";
export { compactLocations } from "./compactLocations.js";
export { inferStorageAccess } from "./inferStorageAccess.js";
export { resolveHoles } from "./resolveHoles.js";
export type { HoleValue, Holes } from "./resolveHoles.js";
export { reverseMatrixOps } from "./reverseMatrixOps.js";
export { simplifyTranspose } from "./simplifyTranspose.js";
export { relinkVars } from "./relinkVars.js";
export { extractFusedEntry, extractSingleEntry } from "./extractHelpers.js";
export { pruneToStage } from "./pruneToStage.js";
export { linkHelpers } from "./linkHelpers.js";

export {
  isPure,
  hasSideEffects,
  freeVarsExpr,
  freeVarsLExpr,
  freeVarsStmt,
  readInputs,
  writtenOutputs,
  liveAfter,
  isRExprPure,
} from "./analysis.js";
export type { ScopedName } from "./analysis.js";

export {
  mapExpr,
  mapLExpr,
  mapStmt,
  mapExprChildren,
  mapLExprChildren,
  mapRExpr,
  mapStmtChildren,
} from "./transform.js";
export type {
  ExprMapper,
  LExprMapper,
  StmtMapper,
  StmtChildMapper,
} from "./transform.js";

export {
  substVar,
  substInput,
  substVars,
  substVarsExpr,
  substituteInputs,
  substituteUniforms,
  substituteAttributes,
  substituteInputsInStage,
} from "./substitute.js";

export { uniformsToInputs } from "./uniformsToInputs.js";

export {
  renameInputs,
  renameInputsInStage,
  renameOutputs,
  renameOutputsInStage,
  renameVaryings,
  renameVars,
  renameTypes,
  renameEntries,
  renameFunctions,
} from "./rename.js";
export type { RenameMapping } from "./rename.js";
export { computeAsPoints, COMPUTE_POINTS, deferredLayout } from "./computeAsPoints.js";
export type { ComputePoints, ComputePointSite, ComputePointsOptions, DeferredTarget } from "./computeAsPoints.js";
export { splitFragmentStores } from "./fragmentStores.js";
export type { FragmentStore, FragmentStoreSplit } from "./fragmentStores.js";
