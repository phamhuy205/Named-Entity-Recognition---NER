# -*- coding: utf-8 -*-
import sys
import os

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from phobert_model import CustomHybridTagger

sample_text = """Việt - Lào nhất trí đẩy mạnh hợp tác trong xây dựng Quốc hội điện tử
Chủ tịch Quốc hội Trần Thanh Mẫn và Chủ tịch Quốc hội Lào nhất trí đẩy mạnh hợp tác trong chuyển đổi số, xây dựng Quốc hội điện tử.

Trong cuộc hội đàm hôm nay tại Hà Nội, Chủ tịch Quốc hội Trần Thanh Mẫn và Chủ tịch Quốc hội Lào Sonexay Siphandone nhất trí tiếp tục phối hợp chặt chẽ, triển khai hiệu quả các thỏa thuận cấp cao, văn kiện hợp tác song phương và Chiến lược hợp tác Việt Nam - Lào giai đoạn 2021-2030, theo Bộ Ngoại giao.

Hai bên nhấn mạnh hợp tác Quốc hội là một trụ cột quan trọng trong tổng thể quan hệ Việt Nam - Lào với vai trò củng cố nền tảng pháp lý, giám sát việc thực hiện thỏa thuận cấp cao, góp phần cụ thể hóa các chủ trương, định hướng và thỏa thuận của lãnh đạo cấp cao hai Đảng, hai nước, hỗ trợ nhau cùng phát triển.

Chủ tịch Quốc hội Trần Thanh Mẫn và Chủ tịch Quốc hội Lào nhất trí tiếp tục đẩy mạnh hợp tác giữa hai Quốc hội, tăng cường trao đổi kinh nghiệm xây dựng, hoàn thiện hệ thống pháp luật, tổ chức bộ máy nhà nước, hoạt động của chính quyền địa phương, cũng như công tác giám sát việc thực hiện các thỏa thuận cấp cao và các chương trình, dự án trọng điểm giữa hai nước, đẩy mạnh hợp tác trong chuyển đổi số, xây dựng Quốc hội điện tử, ứng dụng công nghệ mới trong hoạt động nghị viện.
Hai bên nhất trí rà soát Thỏa thuận hợp tác giữa Quốc hội hai nước đã ký tháng 5/2022, cập nhật các nội dung hợp tác phù hợp với yêu cầu phát triển trong giai đoạn mới để xem xét ký trong năm 2027.

Hai Chủ tịch Quốc hội nhấn mạnh tiếp tục tăng cường phối hợp giám sát, đồng hành cùng Chính phủ hai nước triển khai hiệu quả các thỏa thuận đã ký kết, tạo điều kiện thuận lợi cho doanh nghiệp hai nước mở rộng hoạt động đầu tư, kinh doanh, kịp thời tháo gỡ khó khăn, vướng mắc trong quá trình thực hiện các dự án hợp tác.

Việt - Lào sẽ nâng cao hiệu quả hợp tác giáo dục - đào tạo, phát triển nguồn nhân lực, khoa học - công nghệ, y tế, văn hóa và giao lưu nhân dân, tiếp tục quan tâm đào tạo cán bộ, sinh viên Lào tại Việt Nam."""

tagger = CustomHybridTagger()
entities = tagger.predict_entities(sample_text)

print(f"Total entities extracted: {len(entities)}")
for e in entities:
    print(f"[{e['type']:4s}] '{e['text']}' ({e['start']}-{e['end']}) conf={e['confidence']:.2f} src={e.get('source', '')}")

