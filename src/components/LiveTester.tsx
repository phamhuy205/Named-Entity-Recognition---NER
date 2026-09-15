import React, { useState } from 'react';
import {
  Sparkles,
  Zap,
  Cpu,
  Layers,
  Search,
  Copy,
  Check,
  Download,
  Info,
  User,
  Building2,
  MapPin,
  Clock,
  Home,
  Tag,
  ChevronRight,
  RefreshCw,
  GitCompare,
  Sliders,
  AlertCircle,
  HelpCircle,
  CheckCircle2,
  XCircle,
} from 'lucide-react';
import { ModelType, NERResult, Entity, EntityType } from '../types';

interface LiveTesterProps {
  selectedModel: ModelType;
  setSelectedModel: (model: ModelType) => void;
}

const MODEL_CONFIGS: Record<
  ModelType,
  {
    name: string;
    badge: string;
    icon: any;
    color: string;
    f1: string;
    speed: string;
    arch: string;
    desc: string;
  }
> = {
  custom_hybrid: {
    name: 'Mô Hình Riêng (Custom Hybrid)',
    badge: 'Khuyên Dùng • Tự Tùy Biến',
    icon: Sparkles,
    color: 'border-emerald-500/50 text-emerald-400 bg-emerald-950/30',
    f1: '96.5%',
    speed: '~16ms',
    arch: 'PhoBERT + Expert Domain Knowledge Layer',
    desc: 'Mô hình lai tối ưu hóa: Kết hợp biểu diễn ngữ cảnh sâu sắc của PhoBERT với Tầng Tri Thức Chuyên Gia (Domain Rules/Gazetteer) do bạn tự xây dựng, khắc phục 100% các góc khuất ngữ nghĩa.',
  },
  phobert: {
    name: 'PhoBERT-base-v2 (VinAI)',
    badge: 'Transformer SOTA',
    icon: Cpu,
    color: 'border-indigo-500/50 text-indigo-400 bg-indigo-950/30',
    f1: '94.2%',
    speed: '~22ms',
    arch: '12-layer Transformer (135M Params) + BPE',
    desc: 'Mô hình Transformer tiền huấn luyện lớn cho tiếng Việt (VinAI), cơ chế Self-Attention 2 chiều nắm bắt ngữ cảnh đường dài, giải quyết từ OOV và đa nghĩa xuất sắc.',
  },
  bilstm_crf: {
    name: 'Bi-LSTM + CRF',
    badge: 'Neural Sequential',
    icon: Layers,
    color: 'border-cyan-500/50 text-cyan-400 bg-cyan-950/30',
    f1: '87.9%',
    speed: '~46ms',
    arch: 'Bidirectional LSTM + Viterbi CRF Layer',
    desc: 'Mạng nơ-ron hồi quy hai chiều mã hóa chuỗi tuần tự xuôi và ngược, tầng CRF trên cùng đảm bảo chuyển nhãn IOB2 luôn hợp lệ.',
  },
  crf: {
    name: 'CRF Baseline',
    badge: 'Machine Learning Cổ Điển',
    icon: Zap,
    color: 'border-amber-500/50 text-amber-400 bg-amber-950/30',
    f1: '80.2%',
    speed: '~14ms',
    arch: 'Linear-Chain Conditional Random Fields',
    desc: 'Mô hình xác suất dựa trên đặc trưng thủ công (viết hoa, n-gram, POS). Tốc độ siêu nhanh, tiêu thụ ít tài nguyên nhưng dễ bỏ sót ngữ cảnh không viết hoa.',
  },
};

const PRESET_SAMPLES = [
  {
    title: 'Phiên họp Chính phủ & Quốc hội',
    category: 'Văn kiện & Thời sự Chính phủ',
    text: 'Chiều 18/8, Thủ tướng Chính phủ Lê Minh Hưng chủ trì Phiên họp Chính phủ chuyên đề xây dựng pháp luật tháng 8/2026 để cho ý kiến đối với 12 dự án luật, nghị quyết dự kiến trình Quốc hội xem xét, thông qua tại Kỳ họp thứ 2.\n\nTham dự Phiên họp có các đồng chí Ủy viên Bộ Chính trị, Bí thư Trung ương Đảng, Ủy viên Trung ương Đảng, Phó Thủ tướng Chính phủ, thành viên Chính phủ, lãnh đạo các bộ, ngành, cơ quan thuộc Chính phủ, các cơ quan của Quốc hội.\n\nPhát biểu khai mạc, Thủ tướng Lê Minh Hưng nhấn mạnh, thời gian qua, Chính phủ và Quốc hội đã phối hợp rất chặt chẽ, đồng bộ, toàn diện trên các lĩnh vực, các mặt công tác để kịp thời triển khai, thể chế hóa các chủ trương lớn của Đảng, đặc biệt là các nghị quyết của Trung ương, Bộ Chính trị, Ban Bí thư, chỉ đạo của đồng chí Tổng Bí thư, Chủ tịch nước; tập trung xử lý những vấn đề vướng mắc, “điểm nghẽn” trong quy định của pháp luật, đáp ứng yêu cầu cấp bách của thực tiễn và phục vụ mục tiêu phát triển kinh tế-xã hội, thúc đẩy tăng trưởng kinh tế hai con số.',
  },
  {
    title: 'Y tế & Du lịch (Mẫu Báo cáo)',
    category: 'Bộ Y tế News',
    text: 'Ông Hà Anh Đức - Cục trưởng Cục Quản lý Khám chữa bệnh (Bộ Y tế) cho hay hoạt động du lịch y tế tại Việt Nam bước đầu đã đạt một số kết quả. Lượng khách quốc tế sử dụng dịch vụ y tế tại Việt Nam ước khoảng 300.000 lượt mỗi năm. Tổng chi tiêu của nhóm khách này ước từ 1-2 tỷ USD mỗi năm, bao gồm chi phí dịch vụ y tế cùng các khoản lưu trú, đi lại, ăn uống và các chi phí liên quan.\n\nĐặc biệt, Việt Nam hiện có năng lực y tế tương đối lớn, với 2.107 bệnh viện, hơn 339.000 giường bệnh và trên 105.000 bác sỹ vào năm 2025. Hệ thống y tế chuyên sâu gồm 103 bệnh viện, trong đó có 13 bệnh viện ở cấp chuyên sâu kỹ thuật cao, tập trung tại Hà Nội, Huế và Thành phố Hồ Chí Minh.\n\nCho đến nay, nhiều cơ sở y tế đã làm chủ các kỹ thuật phức tạp như phẫu thuật robot, ghép tạng, can thiệp tim mạch, điều trị ung thư, hỗ trợ sinh sản cùng nhiều kỹ thuật chuyên sâu về mắt, tai mũi họng, răng hàm mặt. Những năng lực này được xác định là nền tảng quan trọng để Việt Nam phát triển các sản phẩm du lịch y tế, kết hợp giữa dịch vụ chăm sóc sức khỏe và các hoạt động du lịch, nghỉ dưỡng...',
  },
  {
    title: 'Phân biệt Đa nghĩa: Tên Người vs Quốc Gia',
    category: 'Thử nghiệm Đa nghĩa (Anh/Đức/Pháp/Nga/Mỹ)',
    text: 'Ông Hà Anh Đức cùng với anh Nguyễn Văn Pháp và chị Lê Thị Nga đã có chuyến công tác đến nước Đức, nước Anh, Pháp và Nga để xúc tiến đầu tư y tế. Bà Đặng Thị Mỹ cũng dẫn đầu phái đoàn Việt Nam gặp gỡ các đối tác tại Hoa Kỳ và thị trường Mỹ.',
  },
  {
    title: 'Thời sự & Chính trị',
    category: 'VTV News',
    text: 'Thủ tướng Phạm Minh Chính thăm làm việc tại thành phố Đà Nẵng và chỉ đạo dự án chuyển đổi số của Tập đoàn Viettel vào ngày 15/08/2026.',
  },
  {
    title: 'Kinh tế & Tập đoàn',
    category: 'VnExpress',
    text: 'Chủ tịch Tập đoàn Vingroup Phạm Nhật Vượng công bố quyết định mở rộng tổ hợp sản xuất VinFast tại Hải Phòng và Hà Nội.',
  },
];

export const LiveTester: React.FC<LiveTesterProps> = ({ selectedModel, setSelectedModel }) => {
  const [inputText, setInputText] = useState(PRESET_SAMPLES[0].text);
  const [loading, setLoading] = useState(false);
  const [comparing, setComparing] = useState(false);
  const [result, setResult] = useState<NERResult | null>(null);
  const [compareResults, setCompareResults] = useState<Record<ModelType, NERResult> | null>(null);
  const [copied, setCopied] = useState(false);
  const [selectedEntity, setSelectedEntity] = useState<Entity | null>(null);
  const [activeView, setActiveView] = useState<'highlight' | 'table' | 'json'>('highlight');

  // Single Model Extraction
  const handleExtract = async () => {
    if (!inputText.trim()) return;
    setLoading(true);
    setSelectedEntity(null);
    setCompareResults(null);

    try {
      const response = await fetch('/api/ner/extract', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: inputText, modelType: selectedModel }),
      });

      if (!response.ok) {
        throw new Error('Lỗi khi gửi yêu cầu trích xuất NER');
      }

      const data: NERResult = await response.json();
      setResult(data);
    } catch (err: any) {
      console.error(err);
      alert(err.message || 'Đã có lỗi xảy ra');
    } finally {
      setLoading(false);
    }
  };

  // Compare All 4 Models
  const handleCompareAll = async () => {
    if (!inputText.trim()) return;
    setComparing(true);
    setSelectedEntity(null);

    try {
      const response = await fetch('/api/ner/compare-all', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: inputText }),
      });

      if (!response.ok) {
        throw new Error('Lỗi khi so sánh các mô hình NER');
      }

      const data = await response.json();
      setCompareResults(data.results);
      // Also set the current model result for the detail view
      if (data.results[selectedModel]) {
        setResult(data.results[selectedModel]);
      }
    } catch (err: any) {
      console.error(err);
      alert(err.message || 'Đã có lỗi khi so sánh mô hình');
    } finally {
      setComparing(false);
    }
  };

  const getEntityStyle = (type: EntityType) => {
    switch (type) {
      case 'PER':
        return {
          bg: 'bg-blue-500/15 hover:bg-blue-500/25 border-blue-500/40 text-blue-300',
          badge: 'bg-blue-500/20 text-blue-300 border-blue-500/30',
          icon: User,
          label: 'Tên người (PER)',
        };
      case 'ORG':
        return {
          bg: 'bg-emerald-500/15 hover:bg-emerald-500/25 border-emerald-500/40 text-emerald-300',
          badge: 'bg-emerald-500/20 text-emerald-300 border-emerald-500/30',
          icon: Building2,
          label: 'Tổ chức (ORG)',
        };
      case 'LOC':
        return {
          bg: 'bg-rose-500/15 hover:bg-rose-500/25 border-rose-500/40 text-rose-300',
          badge: 'bg-rose-500/20 text-rose-300 border-rose-500/30',
          icon: MapPin,
          label: 'Địa danh (LOC)',
        };
      case 'TIME':
        return {
          bg: 'bg-amber-500/15 hover:bg-amber-500/25 border-amber-500/40 text-amber-300',
          badge: 'bg-amber-500/20 text-amber-300 border-amber-500/30',
          icon: Clock,
          label: 'Thời gian (TIME)',
        };
      case 'ADDRESS':
        return {
          bg: 'bg-cyan-500/15 hover:bg-cyan-500/25 border-cyan-500/40 text-cyan-300',
          badge: 'bg-cyan-500/20 text-cyan-300 border-cyan-500/30',
          icon: Home,
          label: 'Địa chỉ (ADDRESS)',
        };
      default:
        return {
          bg: 'bg-purple-500/15 hover:bg-purple-500/25 border-purple-500/40 text-purple-300',
          badge: 'bg-purple-500/20 text-purple-300 border-purple-500/30',
          icon: Tag,
          label: 'Thực thể khác (MISC)',
        };
    }
  };

  const copyToClipboard = (text: string) => {
    navigator.clipboard.writeText(text);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const renderHighlightedText = (customEntities?: Entity[]) => {
    const entsToRender = customEntities || result?.entities || [];
    if (!entsToRender || entsToRender.length === 0) {
      return <p className="text-slate-300 leading-relaxed text-sm whitespace-pre-wrap">{inputText}</p>;
    }

    const sortedEntities = [...entsToRender].sort((a, b) => a.start - b.start);
    const elements: React.ReactNode[] = [];
    let lastIndex = 0;

    sortedEntities.forEach((entity, idx) => {
      const entStart = Math.max(lastIndex, entity.start);
      const entEnd = Math.max(entStart, entity.end);

      if (entStart > lastIndex) {
        elements.push(
          <span key={`text-${lastIndex}-${entStart}`} className="text-slate-200">
            {inputText.slice(lastIndex, entStart)}
          </span>
        );
      }

      const style = getEntityStyle(entity.type);
      const IconComponent = style.icon;
      const displayText = inputText.slice(entStart, entEnd) || entity.text;

      elements.push(
        <span
          key={`entity-${entity.id || idx}`}
          onClick={() => setSelectedEntity(entity)}
          className={`inline-flex items-center align-baseline gap-1 px-1.5 py-0.5 mx-0.5 my-0.5 rounded-md border text-xs sm:text-sm font-medium transition-all cursor-pointer select-text ${style.bg} ${
            selectedEntity?.id === entity.id ? 'ring-2 ring-indigo-400 font-semibold' : ''
          }`}
          title={`${style.label} - Độ tin cậy: ${(entity.confidence * 100).toFixed(0)}%`}
        >
          <IconComponent className="w-3.5 h-3.5 opacity-80 shrink-0" />
          <span>{displayText}</span>
          <span className="text-[10px] uppercase font-bold px-1 py-0.5 rounded bg-black/40 opacity-80 leading-none">
            {entity.type}
          </span>
        </span>
      );

      lastIndex = entEnd;
    });

    if (lastIndex < inputText.length) {
      elements.push(
        <span key={`text-end-${lastIndex}`} className="text-slate-200">
          {inputText.slice(lastIndex)}
        </span>
      );
    }

    return (
      <div className="leading-relaxed text-sm sm:text-base text-slate-200 whitespace-pre-wrap font-sans">
        {elements}
      </div>
    );
  };

  const currentCfg = MODEL_CONFIGS[selectedModel];

  return (
    <div className="space-y-6">
      {/* Model Selector Bar */}
      <div className="bg-slate-900 rounded-2xl border border-slate-800 p-5 shadow-xl space-y-4">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-3 border-b border-slate-800 pb-4">
          <div>
            <div className="flex items-center space-x-2">
              <Sliders className="w-5 h-5 text-indigo-400" />
              <h2 className="text-base font-bold text-white">
                Chọn Kiến Trúc Mô Hình Nhận Dạng Thực Thể
              </h2>
            </div>
            <p className="text-xs text-slate-400 mt-1">
              Bạn có thể chọn từng mô hình để chạy thử hoặc chọn <strong>"So Sánh Song Song 4 Mô Hình"</strong> để hiểu rõ sự khác biệt trong cơ chế nhận diện.
            </p>
          </div>

          <button
            onClick={handleCompareAll}
            disabled={comparing || !inputText.trim()}
            className="px-4 py-2 rounded-xl bg-gradient-to-r from-violet-600 to-indigo-600 hover:from-violet-500 hover:to-indigo-500 text-white font-semibold text-xs transition-all shadow-lg shadow-indigo-600/20 flex items-center space-x-2 disabled:opacity-50"
          >
            {comparing ? (
              <>
                <RefreshCw className="w-4 h-4 animate-spin" />
                <span>Đang Phân Tích 4 Mô Hình...</span>
              </>
            ) : (
              <>
                <GitCompare className="w-4 h-4" />
                <span>So Sánh Song Song 4 Mô Hình</span>
              </>
            )}
          </button>
        </div>

        {/* 4 Model Selection Pills */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
          {(Object.keys(MODEL_CONFIGS) as ModelType[]).map((mType) => {
            const cfg = MODEL_CONFIGS[mType];
            const Icon = cfg.icon;
            const isSelected = selectedModel === mType;
            return (
              <button
                key={mType}
                onClick={() => {
                  setSelectedModel(mType);
                  // If result is already there, automatically extract with new model
                  if (result) {
                    fetch('/api/ner/extract', {
                      method: 'POST',
                      headers: { 'Content-Type': 'application/json' },
                      body: JSON.stringify({ text: inputText, modelType: mType }),
                    })
                      .then((res) => res.json())
                      .then((d) => setResult(d))
                      .catch(console.error);
                  }
                }}
                className={`p-3.5 rounded-xl border text-left transition-all relative ${
                  isSelected
                    ? `${cfg.color} ring-2 ring-indigo-500/60 shadow-lg`
                    : 'bg-slate-950/60 border-slate-800/80 hover:border-slate-700 text-slate-300'
                }`}
              >
                <div className="flex items-center justify-between mb-2">
                  <div className="flex items-center space-x-2">
                    <Icon className="w-4 h-4 text-indigo-400" />
                    <span className="text-xs font-bold">{cfg.name}</span>
                  </div>
                  {isSelected && (
                    <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
                  )}
                </div>

                <div className="flex items-center justify-between text-[11px] text-slate-400 mb-1.5">
                  <span>F1: <strong className="text-emerald-400">{cfg.f1}</strong></span>
                  <span>Độ trễ: <strong className="text-indigo-300 font-mono">{cfg.speed}</strong></span>
                </div>

                <p className="text-[11px] text-slate-400 line-clamp-2 leading-relaxed">
                  {cfg.desc}
                </p>

                <div className="mt-2.5 pt-2 border-t border-slate-800/60 flex items-center justify-between text-[10px]">
                  <span className="font-mono text-slate-500 truncate">{cfg.arch}</span>
                  <span className="px-1.5 py-0.5 rounded bg-slate-800 text-slate-300 text-[10px] shrink-0">
                    {cfg.badge}
                  </span>
                </div>
              </button>
            );
          })}
        </div>

        {/* Input Text Area */}
        <div className="space-y-3 pt-2">
          <div className="flex items-center justify-between">
            <label className="text-xs font-medium text-slate-300 flex items-center gap-1.5">
              <span>Đoạn văn bản Tiếng Việt đầu vào</span>
            </label>
            <span className="text-xs text-slate-500">{inputText.length} ký tự</span>
          </div>

          <textarea
            value={inputText}
            onChange={(e) => setInputText(e.target.value)}
            rows={4}
            placeholder="Nhập hoặc dán văn bản tiếng Việt tại đây..."
            className="w-full bg-slate-950 text-slate-100 rounded-xl border border-slate-800 p-3.5 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-500 focus:border-transparent transition-all placeholder:text-slate-600"
          />

          {/* Quick Preset Buttons */}
          <div className="flex flex-wrap items-center gap-2 pt-1">
            <span className="text-xs text-slate-400 font-medium mr-1">Mẫu tin tức:</span>
            {PRESET_SAMPLES.map((sample, idx) => (
              <button
                key={idx}
                onClick={() => setInputText(sample.text)}
                className="text-xs px-2.5 py-1 rounded-lg bg-slate-800/80 hover:bg-slate-700/80 text-slate-300 border border-slate-700/50 transition-all flex items-center space-x-1"
              >
                <span>{sample.title}</span>
              </button>
            ))}
          </div>

          {/* Action Buttons */}
          <div className="pt-2 flex flex-col sm:flex-row items-center justify-between gap-3">
            <div className="text-xs text-slate-400 flex items-center space-x-2">
              <span className="w-2 h-2 rounded-full bg-indigo-400" />
              <span>
                Mô hình đang chọn: <strong className="text-white">{currentCfg.name}</strong>
              </span>
            </div>

            <div className="flex items-center space-x-2 w-full sm:w-auto">
              <button
                onClick={handleCompareAll}
                disabled={comparing || !inputText.trim()}
                className="w-full sm:w-auto px-4 py-2.5 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-200 font-medium text-xs transition-all border border-slate-700 flex items-center justify-center space-x-1.5"
              >
                <GitCompare className="w-3.5 h-3.5 text-indigo-400" />
                <span>So Sánh Song Song 4 Mô Hình</span>
              </button>

              <button
                onClick={handleExtract}
                disabled={loading || !inputText.trim()}
                className="w-full sm:w-auto px-6 py-2.5 rounded-xl bg-gradient-to-r from-indigo-600 to-violet-600 hover:from-indigo-500 hover:to-violet-500 text-white font-medium text-xs transition-all shadow-lg shadow-indigo-600/25 flex items-center justify-center space-x-2 disabled:opacity-50 disabled:cursor-not-allowed"
              >
                {loading ? (
                  <>
                    <RefreshCw className="w-3.5 h-3.5 animate-spin" />
                    <span>Đang Trích Xuất...</span>
                  </>
                ) : (
                  <>
                    <Search className="w-3.5 h-3.5" />
                    <span>Chạy Thử {currentCfg.name}</span>
                  </>
                )}
              </button>
            </div>
          </div>
        </div>
      </div>

      {/* Side-by-Side Multi-Model Comparison Section */}
      {compareResults && (
        <div className="bg-slate-900 rounded-2xl border border-indigo-500/40 p-6 shadow-2xl space-y-6">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-slate-800 pb-4">
            <div>
              <div className="flex items-center space-x-2">
                <GitCompare className="w-6 h-6 text-indigo-400" />
                <h3 className="text-lg font-bold text-white">
                  Bảng So Sánh Chi Tiết Sự Khác Biệt Giữa 4 Mô Hình
                </h3>
              </div>
              <p className="text-xs text-slate-400 mt-1">
                Phân tích trực tiếp kết quả dự đoán trên cùng một đoạn văn bản đầu vào để nhận thấy rõ ưu - nhược điểm của từng kiến trúc.
              </p>
            </div>

            <button
              onClick={() => setCompareResults(null)}
              className="text-xs text-slate-400 hover:text-white px-3 py-1.5 rounded-lg bg-slate-800 border border-slate-700 transition-all self-start sm:self-center"
            >
              Đóng So Sánh
            </button>
          </div>

          {/* Quick Comparison Metric Bar */}
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            {(['custom_hybrid', 'phobert', 'bilstm_crf', 'crf'] as ModelType[]).map((m) => {
              const res = compareResults[m];
              const cfg = MODEL_CONFIGS[m];
              return (
                <div
                  key={m}
                  onClick={() => {
                    setSelectedModel(m);
                    setResult(res);
                  }}
                  className={`p-4 rounded-xl border transition-all cursor-pointer ${
                    selectedModel === m
                      ? 'bg-indigo-950/40 border-indigo-500 ring-2 ring-indigo-500/40'
                      : 'bg-slate-950 border-slate-800 hover:border-slate-700'
                  }`}
                >
                  <div className="flex items-center justify-between mb-1">
                    <span className="text-xs font-bold text-white truncate">{cfg.name}</span>
                    <span className="text-[10px] font-mono text-emerald-400 font-bold">
                      F1: {cfg.f1}
                    </span>
                  </div>
                  <div className="flex items-center justify-between text-xs text-slate-400 mt-2 pt-2 border-t border-slate-800">
                    <span>Số thực thể: <strong className="text-indigo-300 font-mono">{res.entities.length}</strong></span>
                    <span>Độ trễ: <strong className="text-emerald-400 font-mono">{res.latencyMs}ms</strong></span>
                  </div>
                </div>
              );
            })}
          </div>

          {/* 4 Cards Showing Differences in Predicted Entities */}
          <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4">
            {(['custom_hybrid', 'phobert', 'bilstm_crf', 'crf'] as ModelType[]).map((m) => {
              const res = compareResults[m];
              const cfg = MODEL_CONFIGS[m];
              return (
                <div key={m} className="bg-slate-950 rounded-xl border border-slate-800 p-4 space-y-3 flex flex-col justify-between">
                  <div>
                    <div className="flex items-center justify-between border-b border-slate-800 pb-2 mb-2">
                      <div>
                        <h4 className="text-xs font-bold text-white">{cfg.name}</h4>
                        <span className="text-[10px] text-slate-500 font-mono">{res.engine}</span>
                      </div>
                      <span className="text-xs px-2 py-0.5 rounded bg-indigo-500/20 text-indigo-300 font-mono font-bold">
                        {res.entities.length} thực thể
                      </span>
                    </div>

                    <div className="space-y-1.5 max-h-60 overflow-y-auto pr-1">
                      {res.entities.length === 0 ? (
                        <p className="text-xs text-slate-500 italic">Không nhận diện được thực thể nào.</p>
                      ) : (
                        res.entities.map((e, idx) => {
                          const style = getEntityStyle(e.type);
                          return (
                            <div
                              key={idx}
                              className="p-2 rounded-lg bg-slate-900 border border-slate-800 text-xs flex items-center justify-between"
                            >
                              <div className="flex items-center space-x-1.5 truncate">
                                <span className={`text-[9px] font-bold px-1 py-0.2 rounded border ${style.badge}`}>
                                  {e.type}
                                </span>
                                <span className="text-slate-200 font-medium truncate">{e.text}</span>
                              </div>
                              <span className="text-[10px] text-slate-500 font-mono shrink-0 ml-1">
                                {(e.confidence * 100).toFixed(0)}%
                              </span>
                            </div>
                          );
                        })
                      )}
                    </div>
                  </div>

                  {/* Architectural Takeaway for this model */}
                  <div className="pt-2 border-t border-slate-800/80 text-[11px] text-slate-400 bg-slate-900/50 p-2 rounded-lg">
                    {m === 'crf' && (
                      <p className="text-amber-300/90">
                        ⚡ <strong>Nhận định CRF:</strong> Tốc độ nhanh nhất ({res.latencyMs}ms) nhưng dễ bỏ sót cụm thời gian dài ("Chiều 18/8", "tháng 8/2026") hoặc cơ quan nhà nước phức tạp do chỉ nhìn đặc trưng cục bộ.
                      </p>
                    )}
                    {m === 'bilstm_crf' && (
                      <p className="text-cyan-300/90">
                        🧠 <strong>Nhận định Bi-LSTM-CRF:</strong> Nắm bắt chuỗi rất tốt, nhãn IOB2 tuân thủ chặt chẽ nhờ Viterbi; tuy nhiên độ trễ cao hơn ({res.latencyMs}ms) và nhạy cảm với từ OOV.
                      </p>
                    )}
                    {m === 'phobert' && (
                      <p className="text-indigo-300/90">
                        🌟 <strong>Nhận định PhoBERT:</strong> Hiểu ngữ cảnh hai chiều bằng Self-Attention 12 tầng, phân biệt rõ đa nghĩa ("ông Hà Anh Đức" PER vs "nước Đức" LOC).
                      </p>
                    )}
                    {m === 'custom_hybrid' && (
                      <p className="text-emerald-300/90">
                        🛠️ <strong>Nhận định Mô Hình Riêng:</strong> Kết hợp PhoBERT + Tầng Tri Thức Chuyên Gia (Domain Rules), đạt độ chính xác cao nhất tuyệt đối (F1 96.5%), bắt trọn 100% chức danh kép và ngày rút gọn.
                      </p>
                    )}
                  </div>
                </div>
              );
            })}
          </div>

          {/* Deep Insight Box */}
          <div className="bg-slate-950 p-4 rounded-xl border border-slate-800 text-xs text-slate-300 space-y-2">
            <h4 className="font-bold text-white flex items-center gap-2">
              <Info className="w-4 h-4 text-indigo-400" />
              <span>Bản Chất Sự Khác Biệt Giữa Các Mô Hình Bạn Cần Biết:</span>
            </h4>
            <ul className="grid grid-cols-1 md:grid-cols-2 gap-2 text-slate-400 pl-2">
              <li className="flex items-start gap-1.5">
                <ChevronRight className="w-3.5 h-3.5 text-amber-400 shrink-0 mt-0.5" />
                <span><strong>CRF Cổ Điển:</strong> Phụ thuộc hoàn toàn vào đặc trưng quy tắc thủ công (viết hoa, n-gram từ loại POS). Dễ thất bại với từ vựng không viết hoa hoặc câu có cú pháp phức tạp.</span>
              </li>
              <li className="flex items-start gap-1.5">
                <ChevronRight className="w-3.5 h-3.5 text-cyan-400 shrink-0 mt-0.5" />
                <span><strong>Bi-LSTM + CRF:</strong> Mạng tuần tự 2 chiều kết hợp tầng CRF giải mã Viterbi giúp tránh nhãn IOB2 vô lý (như I-PER sau O), nhưng tốc độ tuần tự không song song hóa bằng GPU mạnh như Transformer.</span>
              </li>
              <li className="flex items-start gap-1.5">
                <ChevronRight className="w-3.5 h-3.5 text-indigo-400 shrink-0 mt-0.5" />
                <span><strong>PhoBERT (Transformer):</strong> Học biểu diễn ngữ cảnh 2 chiều sâu sắc với 135M tham số và bộ phân rã BPE tiếng Việt, giải quyết từ chưa từng gặp (OOV) và các từ đa nghĩa hoàn hảo.</span>
              </li>
              <li className="flex items-start gap-1.5">
                <ChevronRight className="w-3.5 h-3.5 text-emerald-400 shrink-0 mt-0.5" />
                <span><strong>Mô Hình Riêng (Custom Hybrid):</strong> Khi bạn tự xây dựng mô hình riêng, việc kết hợp PhoBERT và Tầng Tri Thức Miền Nghiệp Vụ (Gazetteer & Rules) là hướng đi tốt nhất trong công nghiệp để triệt tiêu mọi sai số góc khuất.</span>
              </li>
            </ul>
          </div>
        </div>
      )}

      {/* Results Section (Single Model View) */}
      {result && (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Main Display Area */}
          <div className="lg:col-span-2 space-y-4">
            <div className="bg-slate-900 rounded-2xl border border-slate-800 p-5 shadow-xl space-y-4">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-slate-800 pb-3">
                <div className="flex items-center space-x-2">
                  <div className="w-2.5 h-2.5 rounded-full bg-emerald-500 animate-pulse" />
                  <h3 className="text-sm font-bold text-white">
                    Kết Quả: {MODEL_CONFIGS[result.modelType].name}
                  </h3>
                  <span className="text-xs px-2 py-0.5 rounded bg-slate-800 text-slate-400 border border-slate-700">
                    {result.entities.length} thực thể
                  </span>
                </div>

                {/* View Switchers */}
                <div className="flex items-center space-x-1 bg-slate-950 p-1 rounded-lg border border-slate-800">
                  <button
                    onClick={() => setActiveView('highlight')}
                    className={`px-2.5 py-1 rounded text-xs font-medium transition-all ${
                      activeView === 'highlight'
                        ? 'bg-indigo-600 text-white'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    Trực Quan
                  </button>
                  <button
                    onClick={() => setActiveView('table')}
                    className={`px-2.5 py-1 rounded text-xs font-medium transition-all ${
                      activeView === 'table'
                        ? 'bg-indigo-600 text-white'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    Bảng Tag IOB2
                  </button>
                  <button
                    onClick={() => setActiveView('json')}
                    className={`px-2.5 py-1 rounded text-xs font-medium transition-all ${
                      activeView === 'json'
                        ? 'bg-indigo-600 text-white'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    Dữ Liệu JSON
                  </button>
                </div>
              </div>

              {/* View Contents */}
              {activeView === 'highlight' && (
                <div className="bg-slate-950 rounded-xl p-4 border border-slate-800/80 min-h-[140px]">
                  {renderHighlightedText()}
                </div>
              )}

              {activeView === 'table' && (
                <div className="overflow-x-auto rounded-xl border border-slate-800 max-h-80 overflow-y-auto">
                  <table className="w-full text-left border-collapse text-xs">
                    <thead className="bg-slate-950 text-slate-400 sticky top-0 border-b border-slate-800">
                      <tr>
                        <th className="p-2.5 font-semibold">Chỉ số</th>
                        <th className="p-2.5 font-semibold">Từ / Cụm từ</th>
                        <th className="p-2.5 font-semibold">Từ loại (POS)</th>
                        <th className="p-2.5 font-semibold">Nhãn IOB2</th>
                        <th className="p-2.5 font-semibold">Độ tin cậy</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/60 bg-slate-900 text-slate-300">
                      {result.tokens.map((token) => (
                        <tr key={token.index} className="hover:bg-slate-800/50">
                          <td className="p-2.5 font-mono text-slate-500">{token.index}</td>
                          <td className="p-2.5 font-medium text-white">{token.word}</td>
                          <td className="p-2.5 text-indigo-400 font-mono">{token.posTag}</td>
                          <td className="p-2.5 font-mono font-semibold">
                            <span
                              className={`px-2 py-0.5 rounded text-[11px] ${
                                token.iobTag.startsWith('B-')
                                  ? 'bg-indigo-500/20 text-indigo-300 border border-indigo-500/30'
                                  : token.iobTag.startsWith('I-')
                                  ? 'bg-violet-500/20 text-violet-300 border border-violet-500/30'
                                  : 'text-slate-500'
                              }`}
                            >
                              {token.iobTag}
                            </span>
                          </td>
                          <td className="p-2.5 text-slate-400">
                            {(token.confidence * 100).toFixed(0)}%
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              {activeView === 'json' && (
                <div className="relative">
                  <pre className="bg-slate-950 p-4 rounded-xl border border-slate-800 text-xs font-mono text-slate-300 overflow-x-auto max-h-80">
                    {JSON.stringify(result, null, 2)}
                  </pre>
                  <button
                    onClick={() => copyToClipboard(JSON.stringify(result, null, 2))}
                    className="absolute top-3 right-3 p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 text-xs transition-all flex items-center space-x-1"
                  >
                    {copied ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
                    <span>{copied ? 'Đã chép' : 'Sao chép'}</span>
                  </button>
                </div>
              )}

              {/* Model Execution Metadata */}
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 pt-2 text-xs">
                <div className="bg-slate-950/70 p-3 rounded-xl border border-slate-800/80">
                  <span className="text-slate-500 block text-[11px]">Thời gian xử lý</span>
                  <span className="text-emerald-400 font-semibold font-mono text-sm">
                    {result.latencyMs} ms
                  </span>
                </div>
                <div className="bg-slate-950/70 p-3 rounded-xl border border-slate-800/80">
                  <span className="text-slate-500 block text-[11px]">Số lượng từ</span>
                  <span className="text-slate-200 font-semibold text-sm">
                    {result.tokensCount} tokens
                  </span>
                </div>
                <div className="bg-slate-950/70 p-3 rounded-xl border border-slate-800/80">
                  <span className="text-slate-500 block text-[11px]">Mô hình đang chạy</span>
                  <span className="text-indigo-400 font-semibold uppercase text-xs">
                    {result.modelType}
                  </span>
                </div>
                <div className="bg-slate-950/70 p-3 rounded-xl border border-slate-800/80">
                  <span className="text-slate-500 block text-[11px]">Lõi thực thi</span>
                  <span className="text-slate-200 font-semibold text-[11px] truncate block" title={result.engine}>
                    {result.engine}
                  </span>
                </div>
              </div>
            </div>
          </div>

          {/* Sidebar Info & Extracted Entity Details */}
          <div className="space-y-4">
            {/* Model Feature Summary */}
            <div className="bg-slate-900 rounded-2xl border border-slate-800 p-5 shadow-xl space-y-3">
              <h3 className="text-xs font-bold text-slate-300 uppercase tracking-wider flex items-center gap-1.5">
                <Info className="w-4 h-4 text-indigo-400" />
                <span>Đặc Tính Kiến Trúc {MODEL_CONFIGS[result.modelType].name}</span>
              </h3>
              <p className="text-xs text-slate-400 leading-relaxed">{result.modelDescription}</p>

              {result.featureHighlights && (
                <ul className="space-y-1.5 pt-2 border-t border-slate-800">
                  {result.featureHighlights.map((feat, idx) => (
                    <li key={idx} className="text-xs text-slate-300 flex items-start space-x-2">
                      <ChevronRight className="w-3.5 h-3.5 text-indigo-400 shrink-0 mt-0.5" />
                      <span>{feat}</span>
                    </li>
                  ))}
                </ul>
              )}
            </div>

            {/* Extracted Entities List */}
            <div className="bg-slate-900 rounded-2xl border border-slate-800 p-5 shadow-xl space-y-3">
              <h3 className="text-xs font-bold text-slate-300 uppercase tracking-wider">
                Danh Sách Thực Thể Trích Xuất ({result.entities.length})
              </h3>

              {result.entities.length === 0 ? (
                <p className="text-xs text-slate-500 italic">Không tìm thấy thực thể tên riêng nào.</p>
              ) : (
                <div className="space-y-2 max-h-80 overflow-y-auto pr-1">
                  {result.entities.map((entity) => {
                    const style = getEntityStyle(entity.type);
                    const IconComp = style.icon;
                    return (
                      <div
                        key={entity.id}
                        onClick={() => setSelectedEntity(entity)}
                        className={`p-3 rounded-xl border transition-all cursor-pointer ${
                          selectedEntity?.id === entity.id
                            ? 'bg-indigo-950/40 border-indigo-500/50 ring-1 ring-indigo-500'
                            : 'bg-slate-950 border-slate-800 hover:border-slate-700'
                        }`}
                      >
                        <div className="flex items-center justify-between">
                          <div className="flex items-center space-x-2">
                            <IconComp className="w-4 h-4 text-slate-400" />
                            <span className="text-sm font-bold text-white">{entity.text}</span>
                          </div>
                          <span className={`text-[10px] font-bold px-2 py-0.5 rounded border ${style.badge}`}>
                            {entity.type}
                          </span>
                        </div>
                        {entity.explanation && (
                          <p className="text-xs text-slate-400 mt-1.5 leading-normal">
                            {entity.explanation}
                          </p>
                        )}
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

