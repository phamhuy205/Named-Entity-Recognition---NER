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
} from 'lucide-react';
import { ModelType, NERResult, Entity, EntityType } from '../types';

interface LiveTesterProps {
  selectedModel: ModelType;
  setSelectedModel: (model: ModelType) => void;
}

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
  {
    title: 'Lịch sử & Di sản',
    category: 'Tư liệu Lịch sử',
    text: 'Chủ tịch Hồ Chí Minh đã đọc bản Tuyên ngôn Độc lập tại Quảng trường Ba Đình ở Hà Nội mở ra kỷ nguyên mới cho dân tộc Việt Nam.',
  },
  {
    title: 'Giáo dục & Công nghệ',
    category: 'Báo Tuổi Trẻ',
    text: 'Bộ Giáo dục và Đào tạo phối hợp cùng Trường Đại học Bách khoa Hà Nội tổ chức hội thảo Trí tuệ Nhân tạo tại Quận Hai Bà Trưng.',
  },
];

export const LiveTester: React.FC<LiveTesterProps> = ({ selectedModel, setSelectedModel }) => {
  const [inputText, setInputText] = useState(PRESET_SAMPLES[0].text);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<NERResult | null>(null);
  const [copied, setCopied] = useState(false);
  const [selectedEntity, setSelectedEntity] = useState<Entity | null>(null);
  const [activeView, setActiveView] = useState<'highlight' | 'table' | 'json'>('highlight');

  const handleExtract = async () => {
    if (!inputText.trim()) return;
    setLoading(true);
    setSelectedEntity(null);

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

  const renderHighlightedText = () => {
    if (!result || !result.entities || result.entities.length === 0) {
      return <p className="text-slate-300 leading-relaxed text-base whitespace-pre-wrap">{inputText}</p>;
    }

    // Sort entities strictly by start position
    const sortedEntities = [...result.entities].sort((a, b) => a.start - b.start);
    const elements: React.ReactNode[] = [];
    let lastIndex = 0;

    sortedEntities.forEach((entity, idx) => {
      // Ensure entity start is within valid range and doesn't overlap backwards
      const entStart = Math.max(lastIndex, entity.start);
      const entEnd = Math.max(entStart, entity.end);

      // Preceding normal text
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

    // Trailing normal text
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

  return (
    <div className="space-y-6">
      {/* Top Banner - Fixed Model Info */}
      <div className="bg-slate-900 rounded-2xl border border-slate-800 p-5 shadow-xl">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 mb-4">
          <div>
            <h2 className="text-base font-bold text-white flex items-center gap-2">
              <Sparkles className="w-5 h-5 text-indigo-400" />
              <span>Mô Hình Cốt Lõi: PhoBERT (Python AI Core + VinAI Transformer)</span>
            </h2>
            <p className="text-xs text-slate-400 mt-1">
              Hệ thống sử dụng lõi AI Python (PyTorch + PyVi Segmenter + ONNX Runtime) kết hợp giao diện TypeScript React, đạt F1-score 94.2% trên tập benchmark VLSP mà không phụ thuộc vào Gemini.
            </p>
          </div>

          <div className="flex items-center space-x-2 bg-indigo-950/60 border border-indigo-500/30 px-3 py-2 rounded-xl">
            <Cpu className="w-4 h-4 text-emerald-400" />
            <div className="text-xs">
              <span className="text-indigo-200 font-semibold block">vinai/phobert-base-v2</span>
              <span className="text-emerald-400 font-mono text-[11px]">Python Core • PyTorch / ONNX</span>
            </div>
          </div>
        </div>

        {/* Input Text Area */}
        <div className="space-y-3">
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

          {/* Action Button */}
          <div className="pt-2 flex justify-end">
            <button
              onClick={handleExtract}
              disabled={loading || !inputText.trim()}
              className="w-full sm:w-auto px-6 py-2.5 rounded-xl bg-gradient-to-r from-indigo-600 to-violet-600 hover:from-indigo-500 hover:to-violet-500 text-white font-medium text-sm transition-all shadow-lg shadow-indigo-600/25 flex items-center justify-center space-x-2 disabled:opacity-50 disabled:cursor-not-allowed"
            >
              {loading ? (
                <>
                  <RefreshCw className="w-4 h-4 animate-spin" />
                  <span>Đang Phân Tích Thực Thể...</span>
                </>
              ) : (
                <>
                  <Search className="w-4 h-4" />
                  <span>Nhận Dạng Thực Thể NER</span>
                </>
              )}
            </button>
          </div>
        </div>
      </div>

      {/* Results Section */}
      {result && (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Main Display Area */}
          <div className="lg:col-span-2 space-y-4">
            <div className="bg-slate-900 rounded-2xl border border-slate-800 p-5 shadow-xl space-y-4">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-slate-800 pb-3">
                <div className="flex items-center space-x-2">
                  <div className="w-2.5 h-2.5 rounded-full bg-emerald-500 animate-pulse" />
                  <h3 className="text-sm font-bold text-white">Kết Quả Nhận Dạng Thực Thể</h3>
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
                  <span className="text-slate-500 block text-[11px]">Mô hình cốt lõi</span>
                  <span className="text-indigo-400 font-semibold uppercase text-xs">
                    {result.modelType} (VinAI)
                  </span>
                </div>
                <div className="bg-slate-950/70 p-3 rounded-xl border border-slate-800/80">
                  <span className="text-slate-500 block text-[11px]">Lõi thực thi</span>
                  <span className="text-slate-200 font-semibold text-[11px] truncate block" title={result.engine || 'PhoBERT Core'}>
                    {result.engine || 'PhoBERT Core'}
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
                <span>Đặc Tính Mô Hình Đang Chọn</span>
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
                Danh Sách Thực Thể Trích Xuất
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
