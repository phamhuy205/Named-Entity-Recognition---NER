export type EntityType = 'PER' | 'ORG' | 'LOC' | 'ADDRESS' | 'TIME' | 'MISC';

export type ModelType = 'phobert' | 'bilstm_crf' | 'crf' | 'custom_hybrid';

export interface Entity {
  id: string;
  text: string;
  type: EntityType;
  start: number;
  end: number;
  confidence: number;
  explanation?: string;
}

export interface Token {
  index: number;
  word: string;
  posTag?: string;
  iobTag: string;
  entityType?: EntityType | 'O';
  confidence: number;
}

export interface NERResult {
  text: string;
  modelType: ModelType;
  entities: Entity[];
  tokens: Token[];
  latencyMs: number;
  tokensCount: number;
  modelDescription: string;
  featureHighlights?: string[];
  engine?: string;
  isPythonCoreConnected?: boolean;
}

export interface ModelMetrics {
  modelType: ModelType;
  name: string;
  precision: number;
  recall: number;
  f1Score: number;
  latencyMs: number;
  parameters: string;
  memoryUsage: string;
  architecture?: string;
  description?: string;
  entityScores: Record<EntityType, { precision: number; recall: number; f1: number }>;
  strengths: string[];
  weaknesses: string[];
}

export interface ConfusionMatrix {
  labels: string[];
  matrix: number[][];
}

export interface BenchmarkData {
  models: ModelMetrics[];
  confusionMatrices: Record<ModelType, ConfusionMatrix>;
  testSetSize: number;
  updatedAt: string;
}

export type BenchmarkMetrics = BenchmarkData;

export interface DatasetItem {
  id: string;
  title: string;
  source: string;
  rawText: string;
  tokens: { word: string; tag: string }[];
  entities: { text: string; type: EntityType }[];
}

export interface TrainingConfig {
  modelType: ModelType;
  epochs: number;
  batchSize: number;
  learningRate: number;
  dropout: number;
  l2Reg: number;
  embeddingDim: number;
  hiddenDim: number;
  useCrfLayer: boolean;
}

export interface EpochLog {
  epoch: number;
  trainLoss: number;
  valLoss: number;
  trainF1: number;
  valF1: number;
  timeMs: number;
}
