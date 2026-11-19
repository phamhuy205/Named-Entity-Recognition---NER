import React, { useState } from 'react';
import { Navbar } from './components/Navbar';
import { LiveTester } from './components/LiveTester';
import { ModelComparison } from './components/ModelComparison';
import { AnnotationStudio } from './components/AnnotationStudio';
import { TrainingLab } from './components/TrainingLab';
import { CodeReportExporter } from './components/CodeReportExporter';
import { TheoryGuideModal } from './components/TheoryGuideModal';
import { ModelType } from './types';

export default function App() {
  const [activeTab, setActiveTab] = useState<'test' | 'compare' | 'annotate' | 'train' | 'code'>('test');
  const [selectedModel, setSelectedModel] = useState<ModelType>('custom_hybrid');
  const [isTheoryOpen, setIsTheoryOpen] = useState(false);

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 font-sans antialiased selection:bg-indigo-500 selection:text-white flex flex-col">
      {/* Navigation Header */}
      <Navbar
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        selectedModel={selectedModel}
        setSelectedModel={setSelectedModel}
        onOpenTheory={() => setIsTheoryOpen(true)}
      />

      {/* Main Container Content */}
      <main className="flex-1 max-w-screen-2xl w-full mx-auto px-4 sm:px-6 lg:px-10 py-8">
        {activeTab === 'test' && (
          <LiveTester
            selectedModel={selectedModel}
            setSelectedModel={setSelectedModel}
          />
        )}

        {activeTab === 'compare' && <ModelComparison />}

        {activeTab === 'annotate' && <AnnotationStudio />}

        {activeTab === 'train' && <TrainingLab />}

        {activeTab === 'code' && <CodeReportExporter />}
      </main>

      {/* Footer */}
      <footer className="bg-slate-900 border-t border-slate-800/80 py-4 text-center text-xs text-slate-500">
        <div className="max-w-screen-2xl mx-auto px-4 sm:px-6 lg:px-10 flex flex-col sm:flex-row items-center justify-between gap-2">
          <span>
            Đề Tài Môn Học Máy (Machine Learning): Nhận Dạng Thực Thể Tên Riêng (NER) Tiếng Việt
          </span>
          <span className="font-mono text-indigo-400 font-semibold">
            Mô hình chuẩn hóa: PhoBERT-base-v2 (VinAI Pre-trained Transformer)
          </span>
        </div>
      </footer>

      {/* Theory Guide Modal */}
      <TheoryGuideModal isOpen={isTheoryOpen} onClose={() => setIsTheoryOpen(false)} />
    </div>
  );
}
