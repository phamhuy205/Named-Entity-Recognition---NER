import React from 'react';
import { Sparkles, Brain, BarChart3, Tag, Sliders, FileCode, BookOpen, Layers } from 'lucide-react';
import { ModelType } from '../types';

interface NavbarProps {
  activeTab: 'test' | 'compare' | 'annotate' | 'train' | 'code';
  setActiveTab: (tab: 'test' | 'compare' | 'annotate' | 'train' | 'code') => void;
  selectedModel: ModelType;
  setSelectedModel: (model: ModelType) => void;
  onOpenTheory: () => void;
}

export const Navbar: React.FC<NavbarProps> = ({
  activeTab,
  setActiveTab,
  selectedModel,
  setSelectedModel,
  onOpenTheory,
}) => {
  return (
    <header className="bg-slate-900 border-b border-slate-800 sticky top-0 z-50 shadow-md">
      <div className="max-w-screen-2xl mx-auto px-4 sm:px-6 lg:px-10">
        <div className="flex items-center justify-between h-16">
          {/* Logo & Title */}
          <div className="flex items-center space-x-3">
            <div className="w-10 h-10 rounded-xl bg-gradient-to-tr from-indigo-600 to-violet-500 flex items-center justify-center text-white shadow-lg shadow-indigo-500/20">
              <Brain className="w-6 h-6" />
            </div>
            <div>
              <div className="flex items-center space-x-2">
                <h1 className="text-lg font-bold text-white tracking-tight">
                  Vietnamese NER Studio
                </h1>
                <span className="px-2 py-0.5 text-xs font-semibold rounded-full bg-emerald-500/10 text-emerald-400 border border-emerald-500/20 flex items-center gap-1">
                  <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse"></span>
                  Python AI Core + PhoBERT
                </span>
              </div>
              <p className="text-xs text-slate-400">
                Nhận Dạng Thực Thể Tiếng Việt — Lõi Python (PhoBERT) & TypeScript Fullstack UI
              </p>
            </div>
          </div>

          {/* Navigation Tabs */}
          <nav className="hidden xl:flex items-center space-x-1 bg-slate-950/60 p-1.5 rounded-xl border border-slate-800/80">
            <button
              onClick={() => setActiveTab('test')}
              className={`flex items-center space-x-2 px-3 py-1.5 rounded-lg text-xs font-medium transition-all ${
                activeTab === 'test'
                  ? 'bg-indigo-600 text-white shadow-sm'
                  : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/50'
              }`}
            >
              <Sparkles className="w-3.5 h-3.5" />
              <span>Thử Nghiệm</span>
            </button>

            <button
              onClick={() => setActiveTab('compare')}
              className={`flex items-center space-x-2 px-3 py-1.5 rounded-lg text-xs font-medium transition-all ${
                activeTab === 'compare'
                  ? 'bg-indigo-600 text-white shadow-sm'
                  : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/50'
              }`}
            >
              <BarChart3 className="w-3.5 h-3.5" />
              <span>So Sánh Mô Hình</span>
            </button>

            <button
              onClick={() => setActiveTab('annotate')}
              className={`flex items-center space-x-2 px-3 py-1.5 rounded-lg text-xs font-medium transition-all ${
                activeTab === 'annotate'
                  ? 'bg-indigo-600 text-white shadow-sm'
                  : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/50'
              }`}
            >
              <Tag className="w-3.5 h-3.5" />
              <span>Gán Nhãn Dữ Liệu</span>
            </button>

            <button
              onClick={() => setActiveTab('train')}
              className={`flex items-center space-x-2 px-3 py-1.5 rounded-lg text-xs font-medium transition-all ${
                activeTab === 'train'
                  ? 'bg-indigo-600 text-white shadow-sm'
                  : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/50'
              }`}
            >
              <Sliders className="w-3.5 h-3.5" />
              <span>Phòng Huấn Luyện</span>
            </button>

            <button
              onClick={() => setActiveTab('code')}
              className={`flex items-center space-x-2 px-3 py-1.5 rounded-lg text-xs font-medium transition-all ${
                activeTab === 'code'
                  ? 'bg-indigo-600 text-white shadow-sm'
                  : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/50'
              }`}
            >
              <FileCode className="w-3.5 h-3.5" />
              <span>Mã Nguồn & Báo Cáo</span>
            </button>
          </nav>

          {/* Quick Actions */}
          <div className="flex items-center space-x-3">
            <button
              onClick={onOpenTheory}
              className="flex items-center space-x-1.5 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 text-xs font-medium transition-all border border-slate-700/60"
            >
              <BookOpen className="w-3.5 h-3.5 text-amber-400" />
              <span className="hidden sm:inline">Lý Thuyết & Thuật Toán</span>
            </button>
          </div>
        </div>
      </div>

      {/* Mobile Navigation Bar */}
      <div className="xl:hidden flex items-center justify-around bg-slate-950 p-2 border-t border-slate-800 text-xs">
        <button
          onClick={() => setActiveTab('test')}
          className={`flex flex-col items-center py-1 px-2 rounded-lg ${
            activeTab === 'test' ? 'text-indigo-400 font-semibold' : 'text-slate-400'
          }`}
        >
          <Sparkles className="w-4 h-4 mb-0.5" />
          <span>Thử nghiệm</span>
        </button>
        <button
          onClick={() => setActiveTab('compare')}
          className={`flex flex-col items-center py-1 px-2 rounded-lg ${
            activeTab === 'compare' ? 'text-indigo-400 font-semibold' : 'text-slate-400'
          }`}
        >
          <BarChart3 className="w-4 h-4 mb-0.5" />
          <span>So sánh</span>
        </button>
        <button
          onClick={() => setActiveTab('annotate')}
          className={`flex flex-col items-center py-1 px-2 rounded-lg ${
            activeTab === 'annotate' ? 'text-indigo-400 font-semibold' : 'text-slate-400'
          }`}
        >
          <Tag className="w-4 h-4 mb-0.5" />
          <span>Gán nhãn</span>
        </button>
        <button
          onClick={() => setActiveTab('train')}
          className={`flex flex-col items-center py-1 px-2 rounded-lg ${
            activeTab === 'train' ? 'text-indigo-400 font-semibold' : 'text-slate-400'
          }`}
        >
          <Sliders className="w-4 h-4 mb-0.5" />
          <span>Huấn luyện</span>
        </button>
        <button
          onClick={() => setActiveTab('code')}
          className={`flex flex-col items-center py-1 px-2 rounded-lg ${
            activeTab === 'code' ? 'text-indigo-400 font-semibold' : 'text-slate-400'
          }`}
        >
          <FileCode className="w-4 h-4 mb-0.5" />
          <span>Mã nguồn</span>
        </button>
      </div>
    </header>
  );
};
