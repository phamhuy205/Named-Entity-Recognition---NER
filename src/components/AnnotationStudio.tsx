import React, { useState, useEffect } from 'react';
import { Tag, Sparkles, Plus, Download, Copy, Check, FileText, Trash2, Edit3 } from 'lucide-react';
import { DatasetItem, EntityType } from '../types';

export const AnnotationStudio: React.FC = () => {
  const [datasets, setDatasets] = useState<DatasetItem[]>([]);
  const [selectedDatasetId, setSelectedDatasetId] = useState<string>('vlsp-2016-sample-1');
  const [customText, setCustomText] = useState('');
  const [tokens, setTokens] = useState<{ word: string; tag: string; isSelected?: boolean }[]>([]);
  const [activeLabel, setActiveLabel] = useState<EntityType>('PER');
  const [copied, setCopied] = useState(false);
  const [autoLoading, setAutoLoading] = useState(false);

  useEffect(() => {
    fetch('/api/datasets')
      .then((res) => res.json())
      .then((data: DatasetItem[]) => {
        setDatasets(data);
        if (data.length > 0) {
          setTokens(data[0].tokens.map((t) => ({ word: t.word, tag: t.tag })));
        }
      })
      .catch(console.error);
  }, []);

  const handleSelectDataset = (id: string) => {
    setSelectedDatasetId(id);
    const found = datasets.find((d) => d.id === id);
    if (found) {
      setTokens(found.tokens.map((t) => ({ word: t.word, tag: t.tag })));
    }
  };

  const handleParseCustomText = () => {
    if (!customText.trim()) return;
    // Simple Vietnamese word splitting
    const words = customText
      .trim()
      .split(/\s+/)
      .map((w) => ({ word: w, tag: 'O' }));
    setTokens(words);
  };

  const toggleTokenSelection = (index: number) => {
    setTokens((prev) =>
      prev.map((t, idx) => (idx === index ? { ...t, isSelected: !t.isSelected } : t))
    );
  };

  const applyLabelToSelected = (label: EntityType) => {
    const selectedIndices = tokens
      .map((t, idx) => (t.isSelected ? idx : -1))
      .filter((i) => i !== -1);

    if (selectedIndices.length === 0) return;

    setTokens((prev) => {
      const next = [...prev];
      selectedIndices.forEach((idx, i) => {
        const iobTag = i === 0 ? `B-${label}` : `I-${label}`;
        next[idx] = { ...next[idx], tag: iobTag, isSelected: false };
      });
      return next;
    });
  };

  const clearLabels = () => {
    setTokens((prev) => prev.map((t) => ({ ...t, tag: 'O', isSelected: false })));
  };

  const handleAutoAnnotate = async () => {
    const rawSentence = tokens.map((t) => t.word).join(' ');
    if (!rawSentence) return;

    setAutoLoading(true);
    try {
      const res = await fetch('/api/ner/annotate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: rawSentence }),
      });
      const data = await res.json();
      if (data.tokens) {
        setTokens(
          data.tokens.map((t: any) => ({
            word: t.word,
            tag: t.iobTag || 'O',
          }))
        );
      }
    } catch (err) {
      console.error(err);
      alert('Không thể tự động gán nhãn');
    } finally {
      setAutoLoading(false);
    }
  };

  const generateCoNLLString = () => {
    return tokens.map((t) => `${t.word}\t${t.tag}`).join('\n');
  };

  const handleDownloadCoNLL = () => {
    const content = generateCoNLLString();
    const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `vietnamese_ner_dataset_${Date.now()}.conll`;
    link.click();
  };

  const copyCoNLL = () => {
    navigator.clipboard.writeText(generateCoNLLString());
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  return (
    <div className="space-y-6">
      {/* Header Banner */}
      <div className="bg-slate-900 rounded-2xl border border-slate-800 p-6 shadow-xl">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div>
            <div className="flex items-center space-x-2">
              <Tag className="w-6 h-6 text-indigo-400" />
              <h2 className="text-lg font-bold text-white">Xưởng Gán Nhãn & Tạo Bộ Dữ Liệu NER</h2>
            </div>
            <p className="text-xs text-slate-400 mt-1">
              Hỗ trợ tự gán nhãn dữ liệu chuẩn CoNLL 2003 IOB2 hoặc khai thác các tập mẫu VLSP 2016/2018.
            </p>
          </div>

          <div className="flex items-center space-x-2">
            <button
              onClick={handleAutoAnnotate}
              disabled={autoLoading || tokens.length === 0}
              className="px-4 py-2 rounded-xl bg-gradient-to-r from-violet-600 to-indigo-600 hover:from-violet-500 hover:to-indigo-500 text-white font-medium text-xs transition-all shadow-md flex items-center space-x-1.5 disabled:opacity-50"
            >
              <Sparkles className="w-3.5 h-3.5" />
              <span>{autoLoading ? 'Đang Tự Gán Nhãn AI...' : 'Tự Động Gán Nhãn AI'}</span>
            </button>

            <button
              onClick={handleDownloadCoNLL}
              className="px-4 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-200 font-medium text-xs transition-all border border-slate-700 flex items-center space-x-1.5"
            >
              <Download className="w-3.5 h-3.5" />
              <span>Tải Bảng CoNLL (.txt)</span>
            </button>
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Left Column: Data Input & Dataset Selector */}
        <div className="space-y-4">
          {/* Preset Dataset Selection */}
          <div className="bg-slate-900 rounded-2xl border border-slate-800 p-5 shadow-xl space-y-3">
            <h3 className="text-xs font-bold text-slate-300 uppercase tracking-wider">
              Chọn Tập Dữ Liệu Mẫu
            </h3>
            <div className="space-y-2">
              {datasets.map((ds) => (
                <button
                  key={ds.id}
                  onClick={() => handleSelectDataset(ds.id)}
                  className={`w-full text-left p-3 rounded-xl border transition-all text-xs ${
                    selectedDatasetId === ds.id
                      ? 'bg-indigo-950/50 border-indigo-500 text-white font-medium'
                      : 'bg-slate-950 border-slate-800 text-slate-400 hover:bg-slate-900'
                  }`}
                >
                  <div className="font-semibold text-slate-200">{ds.title}</div>
                  <div className="text-[11px] text-slate-500 mt-1">{ds.source}</div>
                </button>
              ))}
            </div>
          </div>

          {/* Custom Text Input Area */}
          <div className="bg-slate-900 rounded-2xl border border-slate-800 p-5 shadow-xl space-y-3">
            <h3 className="text-xs font-bold text-slate-300 uppercase tracking-wider flex items-center gap-1.5">
              <Edit3 className="w-4 h-4 text-indigo-400" />
              <span>Dán Bài Báo Hoặc Văn Bản Mới</span>
            </h3>

            <textarea
              value={customText}
              onChange={(e) => setCustomText(e.target.value)}
              rows={3}
              placeholder="Dán câu văn hoặc đoạn văn bản tiếng Việt từ các trang báo online tại đây..."
              className="w-full bg-slate-950 text-slate-200 rounded-xl border border-slate-800 p-3 text-xs focus:outline-none focus:ring-2 focus:ring-indigo-500"
            />

            <button
              onClick={handleParseCustomText}
              disabled={!customText.trim()}
              className="w-full py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-200 font-medium text-xs transition-all border border-slate-700 disabled:opacity-50"
            >
              Phân Tách Từ Để Gán Nhãn
            </button>
          </div>
        </div>

        {/* Middle & Right: Interactive Annotation Board */}
        <div className="lg:col-span-2 space-y-4">
          <div className="bg-slate-900 rounded-2xl border border-slate-800 p-5 shadow-xl space-y-4">
            {/* Label Palette Bar */}
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-slate-800 pb-3">
              <span className="text-xs font-bold text-slate-300">
                1. Chọn các từ bên dưới → 2. Chọn nhãn thực thể để gán:
              </span>

              <div className="flex flex-wrap gap-1.5">
                {(['PER', 'ORG', 'LOC', 'ADDRESS', 'TIME', 'MISC'] as EntityType[]).map((lbl) => (
                  <button
                    key={lbl}
                    onClick={() => applyLabelToSelected(lbl)}
                    className={`px-3 py-1 rounded-lg text-xs font-bold transition-all ${
                      lbl === 'PER'
                        ? 'bg-blue-500/20 text-blue-300 border border-blue-500/40 hover:bg-blue-500/30'
                        : lbl === 'ORG'
                        ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/40 hover:bg-emerald-500/30'
                        : lbl === 'LOC'
                        ? 'bg-rose-500/20 text-rose-300 border border-rose-500/40 hover:bg-rose-500/30'
                        : lbl === 'TIME'
                        ? 'bg-amber-500/20 text-amber-300 border border-amber-500/40 hover:bg-amber-500/30'
                        : lbl === 'ADDRESS'
                        ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40 hover:bg-cyan-500/30'
                        : 'bg-purple-500/20 text-purple-300 border border-purple-500/40 hover:bg-purple-500/30'
                    }`}
                  >
                    + {lbl}
                  </button>
                ))}

                <button
                  onClick={clearLabels}
                  className="px-2.5 py-1 rounded-lg text-xs text-slate-400 bg-slate-950 hover:bg-slate-800 border border-slate-800 flex items-center space-x-1"
                >
                  <Trash2 className="w-3 h-3" />
                  <span>Xóa</span>
                </button>
              </div>
            </div>

            {/* Token Chips Canvas */}
            <div className="bg-slate-950 p-4 rounded-xl border border-slate-800 min-h-[160px] flex flex-wrap gap-2 items-center">
              {tokens.length === 0 ? (
                <p className="text-xs text-slate-500 italic">
                  Chưa có dữ liệu từ. Vui lòng chọn tập mẫu hoặc dán văn bản mới.
                </p>
              ) : (
                tokens.map((t, idx) => {
                  const isTagged = t.tag !== 'O';
                  const isB = t.tag.startsWith('B-');
                  const isI = t.tag.startsWith('I-');

                  return (
                    <button
                      key={idx}
                      onClick={() => toggleTokenSelection(idx)}
                      className={`px-2.5 py-1.5 rounded-lg border text-xs font-medium transition-all flex items-center space-x-1.5 ${
                        t.isSelected
                          ? 'ring-2 ring-indigo-400 bg-indigo-900/60 text-white border-indigo-400'
                          : isTagged
                          ? isB
                            ? 'bg-indigo-500/20 text-indigo-200 border-indigo-500/50'
                            : 'bg-violet-500/20 text-violet-200 border-violet-500/50'
                          : 'bg-slate-900 text-slate-300 border-slate-800 hover:border-slate-700'
                      }`}
                    >
                      <span>{t.word}</span>
                      {isTagged && (
                        <span className="text-[10px] font-mono font-bold uppercase opacity-80 bg-black/40 px-1 rounded">
                          {t.tag}
                        </span>
                      )}
                    </button>
                  );
                })
              )}
            </div>

            {/* CoNLL Live Code Preview */}
            <div className="space-y-2 pt-2">
              <div className="flex items-center justify-between">
                <span className="text-xs font-bold text-slate-400 flex items-center gap-1.5">
                  <FileText className="w-4 h-4 text-indigo-400" />
                  <span>Định Dạng Dữ Liệu Chuẩn CoNLL 2003 IOB2</span>
                </span>

                <button
                  onClick={copyCoNLL}
                  className="px-2.5 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-300 text-xs transition-all flex items-center space-x-1 border border-slate-700"
                >
                  {copied ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
                  <span>{copied ? 'Đã sao chép' : 'Sao chép CoNLL'}</span>
                </button>
              </div>

              <pre className="bg-slate-950 p-4 rounded-xl border border-slate-800 font-mono text-xs text-indigo-300 max-h-52 overflow-y-auto">
                {generateCoNLLString()}
              </pre>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
