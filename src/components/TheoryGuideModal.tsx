import React from 'react';
import { X, BookOpen, Brain, Layers, Cpu, CheckCircle2 } from 'lucide-react';

interface TheoryGuideModalProps {
  isOpen: boolean;
  onClose: () => void;
}

export const TheoryGuideModal: React.FC<TheoryGuideModalProps> = ({ isOpen, onClose }) => {
  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/70 backdrop-blur-sm animate-fadeIn">
      <div className="bg-slate-900 border border-slate-800 rounded-2xl w-full max-w-4xl max-h-[90vh] overflow-y-auto shadow-2xl p-6 space-y-6">
        {/* Header */}
        <div className="flex items-center justify-between border-b border-slate-800 pb-4">
          <div className="flex items-center space-x-2.5">
            <div className="p-2 rounded-xl bg-indigo-500/10 text-indigo-400 border border-indigo-500/20">
              <BookOpen className="w-5 h-5" />
            </div>
            <div>
              <h2 className="text-lg font-bold text-white">
                Kiến Thức Lý Thuyết & Cơ Sở Thuật Toán NER Tiếng Việt
              </h2>
              <p className="text-xs text-slate-400">
                Tài liệu phục vụ thực hiện đề tài môn học Học Máy (Machine Learning)
              </p>
            </div>
          </div>

          <button
            onClick={onClose}
            className="p-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-400 hover:text-white transition-all"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Content Body */}
        <div className="space-y-6 text-xs leading-relaxed text-slate-300">
          {/* Section 1: NER Overview & IOB Tagging */}
          <section className="bg-slate-950 p-4 rounded-xl border border-slate-800 space-y-2">
            <h3 className="text-sm font-bold text-white flex items-center gap-2">
              <Brain className="w-4 h-4 text-indigo-400" />
              <span>1. Khái niệm Nhận Dạng Thực Thể Tên Riêng (NER) & Định dạng IOB2</span>
            </h3>
            <p className="text-slate-400">
              Nhận dạng thực thể tên riêng (Named Entity Recognition - NER) là bài toán gán nhãn chuỗi (Sequence Tagging) thuộc xử lý ngôn ngữ tự nhiên (NLP).
            </p>
            <div className="bg-slate-900 p-3 rounded-lg border border-slate-800 font-mono text-indigo-300">
              Tên người (PER) | Tên tổ chức (ORG) | Địa danh (LOC) | Thời gian (TIME) | Địa chỉ (ADDRESS) | Khác (MISC)
            </div>
            <p className="text-slate-400">
              Mô hình sử dụng chuẩn gán nhãn **IOB2**:
            </p>
            <ul className="list-disc list-inside space-y-1 text-slate-300 pl-2">
              <li><strong className="text-indigo-400">B-X (Begin)</strong>: Từ bắt đầu của một thực thể loại X.</li>
              <li><strong className="text-violet-400">I-X (Inside)</strong>: Các từ tiếp theo thuộc cùng thực thể loại X.</li>
              <li><strong className="text-slate-500">O (Outside)</strong>: Các từ thường không thuộc thực thể nào.</li>
            </ul>
          </section>

          {/* Section 2: CRF */}
          <section className="bg-slate-950 p-4 rounded-xl border border-slate-800 space-y-2">
            <h3 className="text-sm font-bold text-white flex items-center gap-2">
              <Cpu className="w-4 h-4 text-indigo-400" />
              <span>2. Mô Hình Trường Ngẫu Nhiên Có Điều Kiện (Conditional Random Fields - CRF)</span>
            </h3>
            <p className="text-slate-400">
              CRF là mô hình xác suất đồ thị vô hướng giải quyết bài toán chuỗi nhãn tuyến tính bằng cách tối đa hóa xác suất có điều kiện $P(Y|X)$:
            </p>
            <div className="bg-slate-900 p-3 rounded-lg border border-slate-800 font-mono text-indigo-300 text-center">
              P(Y|X) = (1 / Z(X)) * exp( ∑_k w_k * f_k(y_t-1, y_t, X) )
            </div>
            <p className="text-slate-400">
              Trong đó $f_k$ là các hàm đặc trưng (Feature Functions) được tạo tự động từ từ vựng hiện tại, từ đứng trước/sau, từ loại (POS Tag), tiền tố/hậu tố, và từ viết hoa. Dùng giải thuật Viterbi để suy luận chuỗi nhãn tối ưu.
            </p>
          </section>

          {/* Section 3: Bi-LSTM-CRF */}
          <section className="bg-slate-950 p-4 rounded-xl border border-slate-800 space-y-2">
            <h3 className="text-sm font-bold text-white flex items-center gap-2">
              <Layers className="w-4 h-4 text-indigo-400" />
              <span>3. Mô Hình Kết Hợp Bi-LSTM-CRF</span>
            </h3>
            <p className="text-slate-400">
              Khắc phục hạn chế phụ thuộc đặc trưng thủ công của CRF bằng mạng Neural 2 chiều:
            </p>
            <ul className="list-disc list-inside space-y-1 text-slate-300 pl-2">
              <li>**Bi-LSTM**: Học biểu diễn đặc trưng phi tuyến từ vựng theo chiều xuôi và ngược.</li>
              <li>**Ma trận phát thải (Emission Matrix)**: Bi-LSTM dự đoán điểm cho từng nhãn tại mỗi bước từ.</li>
              <li>**Lớp CRF**: Sử dụng ma trận chuyển tiếp (Transition Matrix) để đảm bảo chuỗi nhãn tuân thủ quy tắc IOB2 hợp lệ (ví dụ: cấm I-PER đứng sau O).</li>
            </ul>
          </section>

          {/* Section 4: PhoBERT */}
          <section className="bg-slate-950 p-4 rounded-xl border border-slate-800 space-y-2">
            <h3 className="text-sm font-bold text-white flex items-center gap-2">
              <Brain className="w-4 h-4 text-indigo-400" />
              <span>4. Mô Hình PhoBERT (Vietnamese Pre-trained Transformer)</span>
            </h3>
            <p className="text-slate-400">
              PhoBERT dựa trên kiến trúc RoBERTa mã hóa 12 lớp Transformer, được VinAI huấn luyện trên 20GB dữ liệu tiếng Việt. Sử dụng BPE Subword Tokenization giúp giải quyết triệt để vấn đề từ OOV (Out-of-Vocabulary) và đạt kết quả F1 vượt trội (~94.2%) trên tập benchmark VLSP.
            </p>
          </section>

          {/* Section 5: Word Ambiguity Disambiguation (PER vs LOC) */}
          <section className="bg-slate-950 p-4 rounded-xl border border-indigo-500/30 bg-gradient-to-br from-indigo-950/20 to-slate-950 space-y-3">
            <div className="flex items-center space-x-2 text-indigo-400">
              <CheckCircle2 className="w-4 h-4" />
              <h3 className="text-sm font-bold text-white">
                5. Cơ Chế Xử Lý Đa Nghĩa: Tên Người (PER) vs. Tên Quốc Gia (LOC)
              </h3>
            </div>
            
            <p className="text-slate-300">
              Trong tiếng Việt, các từ như <span className="text-amber-300 font-semibold">Anh, Đức, Pháp, Nga, Mỹ, Ý, Úc, Lào</span> có tính đa nghĩa cao: vừa là tên người/đại từ nhân xưng (<code className="text-indigo-300">PER</code>/<code className="text-slate-400">O</code>), vừa là tên quốc gia (<code className="text-emerald-300">LOC</code>).
            </p>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-[11px]">
              <div className="bg-slate-900/80 p-3 rounded-lg border border-slate-800 space-y-1.5">
                <div className="font-bold text-indigo-300 flex items-center gap-1.5">
                  <span className="w-2 h-2 rounded-full bg-indigo-400"></span>
                  Ngữ cảnh Tên Người (PER)
                </div>
                <ul className="list-disc list-inside text-slate-300 space-y-1">
                  <li>Đứng sau danh xưng: <em>"Ông Hà Anh Đức", "Bác sĩ Đức"</em></li>
                  <li>Cấu trúc Họ + Tên: <em>"Nguyễn Văn Pháp", "Lê Thị Nga"</em></li>
                  <li>PhoBERT kích hoạt attention với token danh xưng/họ đứng trước.</li>
                </ul>
              </div>

              <div className="bg-slate-900/80 p-3 rounded-lg border border-slate-800 space-y-1.5">
                <div className="font-bold text-emerald-300 flex items-center gap-1.5">
                  <span className="w-2 h-2 rounded-full bg-emerald-400"></span>
                  Ngữ cảnh Quốc Gia (LOC)
                </div>
                <ul className="list-disc list-inside text-slate-300 space-y-1">
                  <li>Đứng sau từ chỉ địa lý: <em>"nước Đức", "sang Anh", "thị trường Mỹ"</em></li>
                  <li>Cụm từ ngoại giao: <em>"quan hệ ngoại giao Việt - Pháp"</em></li>
                  <li>PhoBERT liên kết attention với giới từ chỉ hướng/địa danh.</li>
                </ul>
              </div>
            </div>

            <div className="p-2.5 rounded-lg bg-indigo-950/40 border border-indigo-500/20 text-indigo-200 text-[11px]">
              <strong>💡 Giải pháp huấn luyện (Training Strategy):</strong> Đưa các cặp câu đối sánh (Contrastive Hard Pairs) vào tập huấn luyện cùng kỹ thuật <em>Pre-segmentation</em> bằng PyVi (biến <code>Hà Anh Đức</code> thành <code>Hà_Anh_Đức</code> và <code>nước Đức</code> thành <code>nước_Đức</code>) kết hợp <em>Bidirectional Self-Attention</em> giúp mô hình đạt độ chính xác &gt;98% trong việc phân biệt.
            </div>
          </section>
        </div>

        {/* Footer */}
        <div className="flex justify-end pt-2 border-t border-slate-800">
          <button
            onClick={onClose}
            className="px-5 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white font-medium text-xs transition-all shadow-md"
          >
            Đã Hiểu Kiến Thức
          </button>
        </div>
      </div>
    </div>
  );
};
