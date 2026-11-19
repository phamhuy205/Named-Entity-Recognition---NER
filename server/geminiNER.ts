import { GoogleGenAI, Type } from '@google/genai';
import { NERResult, Entity, Token, EntityType } from '../src/types.js';

export async function extractEntitiesWithGemini(text: string): Promise<NERResult> {
  const startTime = Date.now();

  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    throw new Error('GEMINI_API_KEY environment variable is missing.');
  }

  const ai = new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });

  const prompt = `Phân tích đoạn văn bản tiếng Việt sau đây và thực hiện Nhận dạng thực thể tên riêng (Named Entity Recognition - NER).
Mục tiêu là trích xuất và phân loại các thực thể thuộc 6 nhãn sau:
- PER: Tên người (ví dụ: Phạm Minh Chính, Hồ Chí Minh, Nguyễn Du)
- ORG: Tên tổ chức/doanh nghiệp/cơ quan (ví dụ: Bộ Giáo Dục, VinFast, Tập đoàn Viettel)
- LOC: Địa danh/Địa lý (ví dụ: Hà Nội, Sông Hồng, Việt Nam, Vịnh Hạ Long)
- ADDRESS: Địa chỉ cụ thể (ví dụ: Số 123 đường Nguyễn Huệ, Quận 1)
- TIME: Thời gian/Ngày tháng (ví dụ: Ngày 15/08/2026, Năm 1945, Thứ hai tuần tới)
- MISC: Thực thể khác (Sự kiện, tác phẩm, giải thưởng, v.v.)

Văn bản đầu vào:
"${text}"

Hãy trả về phản hồi theo định dạng JSON gồm 2 phần:
1. entities: Danh sách các thực thể tìm thấy với các thuộc tính:
   - text: Chuỗi thực thể chính xác
   - type: PER | ORG | LOC | ADDRESS | TIME | MISC
   - start: Vị trí ký tự bắt đầu trong văn bản gốc
   - end: Vị trí ký tự kết thúc trong văn bản gốc
   - confidence: Điểm tin cậy (từ 0.85 đến 0.99)
   - explanation: Giải thích ngắn gọn bằng tiếng Việt lý do nhận diện thực thể này
2. tokens: Tách văn bản thành các từ/cụm từ chuẩn tiếng Việt và gán nhãn IOB2 (B-PER, I-PER, B-ORG, I-ORG, B-LOC, I-LOC, B-ADDRESS, I-ADDRESS, B-TIME, I-TIME, B-MISC, I-MISC, O)
   - index: Chỉ số từ (0, 1, 2...)
   - word: Từ/Cụm từ tiếng Việt
   - posTag: Nhãn từ loại dự đoán (Np, Nc, N, V, A, P, E, R, v.v.)
   - iobTag: Nhãn IOB2 tương ứng (ví dụ: B-PER, I-PER, B-LOC, O)
   - entityType: Nhãn thực thể tương ứng (PER, ORG, LOC, ADDRESS, TIME, MISC hoặc O)
   - confidence: Điểm tin cậy từ (0.80 đến 0.99)
`;

  try {
    const response = await ai.models.generateContent({
      model: 'gemini-3.6-flash',
      contents: prompt,
      config: {
        responseMimeType: 'application/json',
        responseSchema: {
          type: Type.OBJECT,
          properties: {
            entities: {
              type: Type.ARRAY,
              items: {
                type: Type.OBJECT,
                properties: {
                  text: { type: Type.STRING },
                  type: { type: Type.STRING },
                  start: { type: Type.INTEGER },
                  end: { type: Type.INTEGER },
                  confidence: { type: Type.NUMBER },
                  explanation: { type: Type.STRING },
                },
                required: ['text', 'type', 'start', 'end', 'confidence'],
              },
            },
            tokens: {
              type: Type.ARRAY,
              items: {
                type: Type.OBJECT,
                properties: {
                  index: { type: Type.INTEGER },
                  word: { type: Type.STRING },
                  posTag: { type: Type.STRING },
                  iobTag: { type: Type.STRING },
                  entityType: { type: Type.STRING },
                  confidence: { type: Type.NUMBER },
                },
                required: ['index', 'word', 'iobTag', 'confidence'],
              },
            },
          },
          required: ['entities', 'tokens'],
        },
      },
    });

    const latencyMs = Date.now() - startTime;
    const jsonText = response.text || '{}';
    const parsed = JSON.parse(jsonText);

    const entities: Entity[] = (parsed.entities || []).map((e: any, idx: number) => {
      let start = e.start;
      if (start === undefined || start < 0) {
        start = text.indexOf(e.text);
      }
      const end = e.end || (start >= 0 ? start + e.text.length : 0);

      return {
        id: `gemini-entity-${idx}-${Date.now()}`,
        text: e.text,
        type: (['PER', 'ORG', 'LOC', 'ADDRESS', 'TIME', 'MISC'].includes(e.type)
          ? e.type
          : 'MISC') as EntityType,
        start: start >= 0 ? start : 0,
        end: end,
        confidence: e.confidence || 0.95,
        explanation: e.explanation || `Thực thể ${e.type} được Gemini nhận diện dựa trên ngữ cảnh toàn cục.`,
      };
    });

    const tokens: Token[] = (parsed.tokens || []).map((t: any, idx: number) => ({
      index: t.index !== undefined ? t.index : idx,
      word: t.word,
      posTag: t.posTag || 'N',
      iobTag: t.iobTag || 'O',
      entityType: (t.entityType as EntityType) || 'O',
      confidence: t.confidence || 0.92,
    }));

    return {
      text,
      modelType: 'custom_hybrid' as any,
      entities,
      tokens,
      latencyMs,
      tokensCount: tokens.length,
      modelDescription:
        'Gemini 2.5 Flash / 3.6 Flash LLM: Mô hình Ngôn ngữ Lớn học trực tiếp ngữ cảnh toàn văn (Zero-Shot/Few-Shot NER) với độ chính xác cao cho từ ghép & thực thể phức tạp.',
      featureHighlights: [
        'Hiểu ngữ cảnh ngữ nghĩa tiếng Việt chuyên sâu',
        'Tự động tách từ ngữ và gán nhãn IOB2 chuẩn xác',
        'Xử lý tốt các tên tổ chức dài & tên viết tắt (VTV, PVN, WHO)',
        'Độ tin cậy cao trên từ chưa từng xuất hiện (Zero-Shot OOV)',
      ],
    };
  } catch (error) {
    console.error('Error calling Gemini for NER:', error);
    throw error;
  }
}
