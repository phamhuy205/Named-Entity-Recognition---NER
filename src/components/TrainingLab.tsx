import React, { useState } from 'react';
import { Sliders, Play, RotateCcw, Activity, CheckCircle2, Terminal } from 'lucide-react';
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Legend,
} from 'recharts';
import { EpochLog, ModelType, TrainingConfig } from '../types';

export const TrainingLab: React.FC = () => {
  const [config, setConfig] = useState<TrainingConfig>({
    modelType: 'phobert',
    epochs: 15,
    batchSize: 16,
    learningRate: 0.00002,
    dropout: 0.1,
    l2Reg: 0.01,
    embeddingDim: 768,
    hiddenDim: 768,
    useCrfLayer: false,
  });

  const [isTraining, setIsTraining] = useState(false);
  const [currentEpoch, setCurrentEpoch] = useState(0);
  const [logs, setLogs] = useState<EpochLog[]>([]);

  const handleStartTraining = async () => {
    setIsTraining(true);
    setLogs([]);
    setCurrentEpoch(0);

    for (let ep = 1; ep <= config.epochs; ep++) {
      try {
        const res = await fetch('/api/ner/train-step', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ epoch: ep, config }),
        });
        const data: EpochLog = await res.json();

        // Small delay for simulation realism
        await new Promise((resolve) => setTimeout(resolve, 350));

        setCurrentEpoch(ep);
        setLogs((prev) => [...prev, data]);
      } catch (err) {
        console.error(err);
        break;
      }
    }

    setIsTraining(false);
  };

  const handleReset = () => {
    setLogs([]);
    setCurrentEpoch(0);
    setIsTraining(false);
  };

  return (
    <div className="space-y-6">
      {/* Banner */}
      <div className="bg-slate-900 rounded-2xl border border-slate-800 p-6 shadow-xl">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div>
            <div className="flex items-center space-x-2">
              <Sliders className="w-6 h-6 text-indigo-400" />
              <h2 className="text-lg font-bold text-white">Phòng Thử Nghiệm Huấn Luyện & Tối Ưu NER</h2>
            </div>
            <p className="text-xs text-slate-400 mt-1">
              Thử nghiệm tinh chỉnh tham số (Hyperparameter Tuning) và quan sát đường cong hội tụ (Loss & F1 Curve).
            </p>
          </div>

          <div className="flex items-center space-x-2">
            <button
              onClick={handleStartTraining}
              disabled={isTraining}
              className="px-5 py-2.5 rounded-xl bg-gradient-to-r from-indigo-600 to-violet-600 hover:from-indigo-500 hover:to-violet-500 text-white font-medium text-xs transition-all shadow-lg flex items-center space-x-2 disabled:opacity-50"
            >
              {isTraining ? (
                <>
                  <Activity className="w-4 h-4 animate-spin" />
                  <span>Đang Huấn Luyện ({currentEpoch}/{config.epochs})...</span>
                </>
              ) : (
                <>
                  <Play className="w-4 h-4" />
                  <span>Bắt Đầu Huấn Luyện</span>
                </>
              )}
            </button>

            <button
              onClick={handleReset}
              disabled={isTraining}
              className="p-2.5 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-300 transition-all border border-slate-700 disabled:opacity-50"
            >
              <RotateCcw className="w-4 h-4" />
            </button>
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Left Column: Hyperparameters Configuration */}
        <div className="bg-slate-900 rounded-2xl border border-slate-800 p-5 shadow-xl space-y-4">
          <h3 className="text-xs font-bold text-slate-300 uppercase tracking-wider">
            Cấu Hình Siêu Tham Số (Hyperparameters)
          </h3>

          <div className="space-y-4 text-xs">
            {/* Model Architecture Selection */}
            <div>
              <label className="text-slate-400 font-medium block mb-1">Mô hình huấn luyện</label>
              <div className="w-full bg-slate-950 text-indigo-300 font-medium rounded-xl border border-indigo-500/30 p-2.5 flex items-center justify-between">
                <span>PhoBERT-base-v2 (VinAI Transformer)</span>
                <span className="text-[10px] bg-indigo-500/20 px-2 py-0.5 rounded text-indigo-300">Cố định</span>
              </div>
            </div>

            {/* Epochs Slider */}
            <div>
              <div className="flex justify-between text-slate-400 mb-1">
                <span>Số Epochs</span>
                <span className="font-mono text-indigo-400">{config.epochs}</span>
              </div>
              <input
                type="range"
                min={5}
                max={30}
                value={config.epochs}
                onChange={(e) => setConfig({ ...config, epochs: parseInt(e.target.value) })}
                className="w-full accent-indigo-500"
              />
            </div>

            {/* Batch Size */}
            <div>
              <label className="text-slate-400 font-medium block mb-1">Batch Size</label>
              <div className="grid grid-cols-4 gap-1.5">
                {[8, 16, 32, 64].map((bs) => (
                  <button
                    key={bs}
                    onClick={() => setConfig({ ...config, batchSize: bs })}
                    className={`py-1.5 rounded-lg border font-mono transition-all ${
                      config.batchSize === bs
                        ? 'bg-indigo-600 text-white border-indigo-500'
                        : 'bg-slate-950 text-slate-400 border-slate-800 hover:border-slate-700'
                    }`}
                  >
                    {bs}
                  </button>
                ))}
              </div>
            </div>

            {/* Learning Rate Slider */}
            <div>
              <div className="flex justify-between text-slate-400 mb-1">
                <span>Tốc độ học (Learning Rate)</span>
                <span className="font-mono text-indigo-400">{config.learningRate}</span>
              </div>
              <input
                type="range"
                min={0.0001}
                max={0.01}
                step={0.0005}
                value={config.learningRate}
                onChange={(e) => setConfig({ ...config, learningRate: parseFloat(e.target.value) })}
                className="w-full accent-indigo-500"
              />
            </div>

            {/* Dropout Rate */}
            <div>
              <div className="flex justify-between text-slate-400 mb-1">
                <span>Tỷ lệ Dropout</span>
                <span className="font-mono text-indigo-400">{config.dropout}</span>
              </div>
              <input
                type="range"
                min={0.1}
                max={0.5}
                step={0.05}
                value={config.dropout}
                onChange={(e) => setConfig({ ...config, dropout: parseFloat(e.target.value) })}
                className="w-full accent-indigo-500"
              />
            </div>

            {/* Hidden Dimension */}
            <div>
              <label className="text-slate-400 font-medium block mb-1">Kích thước Hidden LSTM</label>
              <select
                value={config.hiddenDim}
                onChange={(e) => setConfig({ ...config, hiddenDim: parseInt(e.target.value) })}
                className="w-full bg-slate-950 text-slate-200 rounded-xl border border-slate-800 p-2.5 focus:outline-none"
              >
                <option value={128}>128 units</option>
                <option value={256}>256 units (Standard)</option>
                <option value={512}>512 units (Heavy)</option>
              </select>
            </div>
          </div>
        </div>

        {/* Right Column: Training Graphs & Epoch Logs */}
        <div className="lg:col-span-2 space-y-4">
          {/* Charts Container */}
          <div className="bg-slate-900 rounded-2xl border border-slate-800 p-5 shadow-xl space-y-4">
            <div className="flex items-center justify-between border-b border-slate-800 pb-3">
              <h3 className="text-sm font-bold text-white flex items-center gap-2">
                <Activity className="w-4 h-4 text-indigo-400" />
                <span>Đường Cong Huấn Luyện (Loss & Val F1 Curve)</span>
              </h3>
              {logs.length > 0 && (
                <span className="text-xs text-emerald-400 font-mono font-bold">
                  Epoch {logs[logs.length - 1].epoch} / {config.epochs} - F1:{' '}
                  {logs[logs.length - 1].valF1}%
                </span>
              )}
            </div>

            <div className="h-64 w-full pt-2">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={logs} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.5} />
                  <XAxis dataKey="epoch" stroke="#94a3b8" tick={{ fontSize: 11 }} />
                  <YAxis stroke="#94a3b8" tick={{ fontSize: 11 }} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0f172a',
                      borderColor: '#334155',
                      borderRadius: '12px',
                      fontSize: '12px',
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: '11px' }} />
                  <Line type="monotone" dataKey="trainLoss" name="Train Loss" stroke="#f43f5e" strokeWidth={2} dot={false} />
                  <Line type="monotone" dataKey="valLoss" name="Val Loss" stroke="#f59e0b" strokeWidth={2} dot={false} />
                  <Line type="monotone" dataKey="valF1" name="Val F1 Score (%)" stroke="#10b981" strokeWidth={2.5} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Console Epoch Progress Log */}
          <div className="bg-slate-900 rounded-2xl border border-slate-800 p-5 shadow-xl space-y-3">
            <h3 className="text-xs font-bold text-slate-300 uppercase tracking-wider flex items-center gap-1.5">
              <Terminal className="w-4 h-4 text-indigo-400" />
              <span>Nhật Ký Quá Trình Huấn Luyện (Console Output)</span>
            </h3>

            <div className="bg-slate-950 p-4 rounded-xl border border-slate-800 font-mono text-xs text-slate-300 max-h-48 overflow-y-auto space-y-1">
              {logs.length === 0 ? (
                <p className="text-slate-600 italic">Bấm "Bắt Đầu Huấn Luyện" để chạy giả lập epoch...</p>
              ) : (
                logs.map((log) => (
                  <div key={log.epoch} className="flex items-center space-x-3 hover:bg-slate-900/50 p-0.5 rounded">
                    <span className="text-indigo-400 font-bold">Epoch [{log.epoch}/{config.epochs}]</span>
                    <span className="text-slate-400">Loss: {log.trainLoss}</span>
                    <span className="text-amber-400">Val Loss: {log.valLoss}</span>
                    <span className="text-emerald-400 font-bold">Val F1: {log.valF1}%</span>
                    <span className="text-slate-600 ml-auto">{log.timeMs}ms</span>
                  </div>
                ))
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
