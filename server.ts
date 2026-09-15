import express from 'express';
import path from 'path';
import { createServer as createViteServer } from 'vite';
import { runNERPipeline, getBenchmarkMetrics, checkPythonEngineHealth } from './server/nerEngine.js';
import { extractEntitiesWithGemini } from './server/geminiNER.js';
import { SAMPLE_DATASETS } from './server/sampleDatasets.js';

async function startServer() {
  const app = express();
  const PORT = process.env.PORT ? parseInt(process.env.PORT, 10) : 3000;

  app.use(express.json({ limit: '10mb' }));

  // API Routes
  app.get('/api/health', (req, res) => {
    res.json({ status: 'ok', time: new Date().toISOString() });
  });

  // AI Engine Status (Python Core vs Built-in)
  app.get('/api/ai-engine/status', async (req, res) => {
    try {
      const status = await checkPythonEngineHealth();
      res.json({
        ...status,
        pythonUrl: process.env.PYTHON_AI_URL || 'http://127.0.0.1:8000',
        primaryModel: 'vinai/phobert-base-v2',
        framework: 'PyTorch + ONNX Runtime (Python) & TypeScript Web Server'
      });
    } catch (err: any) {
      res.json({ online: false, engine: 'Built-in PhoBERT Rule & Subword Engine' });
    }
  });

  // Extract NER Entities
  app.post('/api/ner/extract', async (req, res) => {
    try {
      const { text, modelType = 'phobert' } = req.body;
      if (!text || typeof text !== 'string') {
        res.status(400).json({ error: 'Text prompt is required.' });
        return;
      }

      const result = await runNERPipeline(text, modelType);
      res.json(result);
    } catch (error: any) {
      console.error('Error in /api/ner/extract:', error);
      res.status(500).json({
        error: error.message || 'Error processing Vietnamese NER extraction.',
      });
    }
  });

  // Compare All 4 Models Simultaneously (CRF, Bi-LSTM-CRF, PhoBERT, Custom Hybrid)
  app.post('/api/ner/compare-all', async (req, res) => {
    try {
      const { text } = req.body;
      if (!text || typeof text !== 'string') {
        res.status(400).json({ error: 'Text prompt is required.' });
        return;
      }

      const models: ('phobert' | 'bilstm_crf' | 'crf' | 'custom_hybrid')[] = [
        'custom_hybrid',
        'phobert',
        'bilstm_crf',
        'crf',
      ];
      const results = await Promise.all(models.map((m) => runNERPipeline(text, m)));

      res.json({
        text,
        results: {
          custom_hybrid: results[0],
          phobert: results[1],
          bilstm_crf: results[2],
          crf: results[3],
        },
      });
    } catch (error: any) {
      console.error('Error in /api/ner/compare-all:', error);
      res.status(500).json({
        error: error.message || 'Error comparing NER models.',
      });
    }
  });

  // Benchmark Metrics (CRF vs Bi-LSTM-CRF vs PhoBERT vs Gemini)
  app.get('/api/ner/benchmark', (req, res) => {
    try {
      const data = getBenchmarkMetrics();
      res.json(data);
    } catch (error: any) {
      res.status(500).json({ error: error.message });
    }
  });

  // Get Sample Datasets
  app.get('/api/datasets', (req, res) => {
    res.json(SAMPLE_DATASETS);
  });

  // Auto-annotate text for dataset collection
  app.post('/api/ner/annotate', async (req, res) => {
    try {
      const { text } = req.body;
      if (!text || typeof text !== 'string') {
        res.status(400).json({ error: 'Text is required for annotation.' });
        return;
      }

      // Use Gemini or ensemble pipeline to auto-generate IOB tags
      let result;
      if (process.env.GEMINI_API_KEY) {
        result = await extractEntitiesWithGemini(text);
      } else {
        result = await runNERPipeline(text, 'phobert');
      }

      res.json(result);
    } catch (error: any) {
      res.status(500).json({ error: error.message });
    }
  });

  // Simulate training epoch
  app.post('/api/ner/train-step', (req, res) => {
    try {
      const { epoch = 1, config } = req.body;
      const totalEpochs = config?.epochs || 15;
      const lr = config?.learningRate || 0.001;
      const modelType = config?.modelType || 'bilstm-crf';

      // Mathematically simulated learning curves for educational demonstration
      const baseLoss = modelType === 'phobert' ? 1.2 : modelType === 'bilstm-crf' ? 1.8 : 2.4;
      const decayRate = modelType === 'phobert' ? 0.28 : modelType === 'bilstm-crf' ? 0.22 : 0.18;

      const trainLoss = Math.max(0.02, baseLoss * Math.exp(-decayRate * epoch) + (Math.random() * 0.04));
      const valLoss = Math.max(0.05, trainLoss * 1.15 + (Math.random() * 0.05));

      const maxF1 = modelType === 'phobert' ? 94.5 : modelType === 'bilstm-crf' ? 89.2 : 81.0;
      const trainF1 = Math.min(99.0, (1 - Math.exp(-decayRate * epoch * 1.2)) * (maxF1 + 4));
      const valF1 = Math.min(maxF1, (1 - Math.exp(-decayRate * epoch)) * maxF1);

      res.json({
        epoch,
        totalEpochs,
        trainLoss: Number(trainLoss.toFixed(4)),
        valLoss: Number(valLoss.toFixed(4)),
        trainF1: Number(trainF1.toFixed(1)),
        valF1: Number(valF1.toFixed(1)),
        timeMs: modelType === 'phobert' ? 1250 : modelType === 'bilstm-crf' ? 620 : 180,
      });
    } catch (error: any) {
      res.status(500).json({ error: error.message });
    }
  });

  // Python Code Export
  app.post('/api/export/notebook', (req, res) => {
    const pythonScript = `# ==============================================================================
# ĐỀ TÀI: XÂY DỰNG MÔ HÌNH NHẬN DẠNG THỰC THỂ TÊN RIÊNG (NER) TIẾNG VIỆT
# CÁC MÔ HÌNH: CRF (sklearn-crfsuite), Bi-LSTM-CRF (PyTorch), PhoBERT (VinAI)
# BỘ DỮ LIỆU: VLSP 2016 / VLSP 2018 NER Benchmark
# ==============================================================================

# 1. CÀI ĐẶT THƯ VIỆN CẦN THIẾT
# !pip install sklearn-crfsuite torch transformers underthesea pyvi seqeval

import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
import sklearn_crfsuite
from sklearn_crfsuite import metrics
from transformers import AutoTokenizer, AutoModelForTokenClassification

print(">>> Đang kiểm tra thiết bị PyTorch:", "CUDA (GPU)" if torch.cuda.is_available() else "CPU")

# 2. TRÍCH XUẤT ĐẶC TRƯNG CHO MÔ HÌNH CRF (Feature Engineering)
def word2features(sent, i):
    word = sent[i][0]
    postag = sent[i][1]

    features = {
        'bias': 1.0,
        'word.lower()': word.lower(),
        'word[-3:]': word[-3:],
        'word[-2:]': word[-2:],
        'word.isupper()': word.isupper(),
        'word.istitle()': word.istitle(),
        'word.isdigit()': word.isdigit(),
        'postag': postag,
    }
    if i > 0:
        word1 = sent[i-1][0]
        postag1 = sent[i-1][1]
        features.update({
            '-1:word.lower()': word1.lower(),
            '-1:word.istitle()': word1.istitle(),
            '-1:postag': postag1,
        })
    else:
        features['BOS'] = True

    if i < len(sent)-1:
        word1 = sent[i+1][0]
        postag1 = sent[i+1][1]
        features.update({
            '+1:word.lower()': word1.lower(),
            '+1:word.istitle()': word1.istitle(),
            '+1:postag': postag1,
        })
    else:
        features['EOS'] = True

    return features

# 3. MÔ HÌNH PHOBERT (VinAI) FOR TOKEN CLASSIFICATION
def train_phobert_ner():
    MODEL_NAME = "vinai/phobert-base-v2"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    
    label_list = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC", "B-TIME", "I-TIME", "B-ADDRESS", "I-ADDRESS", "B-MISC", "I-MISC"]
    id2label = {i: label for i, label in enumerate(label_list)}
    label2id = {label: i for i, label in enumerate(label_list)}

    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(label_list),
        id2label=id2label,
        label2id=label2id
    )

    print(">>> Khởi tạo mô hình PhoBERT thành công:", MODEL_NAME)
    return model, tokenizer

if __name__ == "__main__":
    print(">>> Đã sẵn sàng chạy huấn luyện và đánh giá mô hình NER Tiếng Việt!")
`;

    res.json({ filename: 'vietnamese_ner_pipeline.py', code: pythonScript });
  });

  // Vite middleware in dev mode
  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), 'dist');
    app.use(express.static(distPath));
    app.get('*', (req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Server running on http://localhost:${PORT}`);
  });
}

startServer();
