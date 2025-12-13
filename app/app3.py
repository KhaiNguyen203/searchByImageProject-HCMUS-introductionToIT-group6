import os
import gradio as gr
import google.generativeai as genai
from PIL import Image
import numpy as np
import urllib.parse
import json
import traceback
import re

# --- CẤU HÌNH API ---
# Key bạn đã cung cấp
API_KEY = "AIzaSyB3gcH_bZi0oB1sVDd36-TgFKIPj2EE8Vk"
genai.configure(api_key=API_KEY)

# --- TỰ ĐỘNG CHỌN MODEL (Ưu tiên Pro) ---
def get_best_model():
    print("* Đang kiểm tra danh sách model khả dụng cho Key này...")
    try:
        valid_models = []
        # Lấy danh sách model hỗ trợ generateContent
        try:
            for m in genai.list_models():
                if 'generateContent' in m.supported_generation_methods:
                    valid_models.append(m.name)
        except Exception as e:
            print(f"* Lỗi kết nối lấy danh sách model: {e}")
            # Nếu lỗi mạng/list, vẫn tiếp tục để thử fallback
        
        print(f"* Danh sách model tìm thấy: {valid_models}")

        # Ưu tiên chọn theo thứ tự: Pro -> Flash -> Vision
        # Lưu ý: Hiện tại Google chưa có 'Gemini 3 Pro', bản mạnh nhất là 'Gemini 1.5 Pro'
        priority_list = [
            'models/gemini-1.5-pro',        # Bản Pro ổn định (Mạnh nhất)
            'models/gemini-1.5-pro-latest', # Bản Pro mới nhất
            'models/gemini-1.5-flash',      # Bản Flash (Nhanh)
            'models/gemini-pro-vision',     # Bản cũ
        ]

        selected_name = None
        for model_name in priority_list:
            if model_name in valid_models:
                selected_name = model_name
                break
        
        # Fallback: Nếu không khớp tên nào, lấy model đầu tiên có chữ 'vision' hoặc 'gemini'
        if selected_name is None and valid_models:
             for m in valid_models:
                 # Chọn model multimodal (1.5 hoặc vision)
                 if 'vision' in m or '1.5' in m:
                     selected_name = m
                     break
        
        # Nếu vẫn không thấy (do lỗi list_models hoặc list rỗng), ép dùng 1.5 Pro
        if selected_name is None:
            selected_name = 'models/gemini-1.5-pro'

        # Làm sạch tên model
        clean_name = selected_name.replace('models/', '') if selected_name.startswith('models/') else selected_name

        print(f"* Đã chọn model: {clean_name}")
        return genai.GenerativeModel(clean_name), clean_name

    except Exception as e:
        print(f"* Lỗi khởi tạo model: {e}")
        print("* Đang thử dùng model mặc định 'gemini-1.5-pro'...")
        return genai.GenerativeModel('gemini-1.5-pro'), "gemini-1.5-pro (Forced)"

# Khởi tạo model và lấy tên để hiển thị
model, model_name_str = get_best_model()

def process_with_gemini(image):
    """
    Hàm xử lý chính: Gửi ảnh lên Gemini -> Nhận về JSON (Text + Keywords)
    """
    if image is None:
        return "Chưa có ảnh đầu vào.", "", ""

    try:
        # 1. Chuyển đổi ảnh từ Numpy (Gradio) sang PIL Image
        if isinstance(image, np.ndarray):
            pil_image = Image.fromarray(image)
        else:
            return "* Lỗi định dạng ảnh không hỗ trợ.", "", ""

        # 2. Tạo câu lệnh (Prompt) cho Gemini
        # Điều chỉnh prompt để phù hợp với độ thông minh của bản Pro
        prompt = """
        Bạn là một mô hình OCR chuyên nghiệp.
        Hãy thực hiện 2 nhiệm vụ sau với hình ảnh này:
        1. Trích xuất CHÍNH XÁC toàn bộ văn bản (OCR) có trong ảnh, giữ nguyên ngôn ngữ tiếng Việt (Phần nào không dấu hãy giữ nguyên không dấu, phần nào có dấu hãy giữ nguyên có dấu).
        3. Chỉ trích xuất, không mô tả thêm bất kỳ văn bản nào không có trong hình.
        
        Hãy trả về kết quả CHỈ LÀ MỘT JSON duy nhất (không có markdown) với định dạng sau:
        {
            "full_text": "nội dung văn bản trích xuất được...",
            "keywords": ["từ khóa 1", "từ khóa 2", "từ khóa 3"]
        }
        """

        # 3. Gửi yêu cầu lên Google
        print(f"* Đang gửi ảnh lên Gemini ({model_name_str})...")
        # Bản Pro có thể mất nhiều thời gian hơn Flash
        response = model.generate_content([prompt, pil_image])
        
        # 4. Xử lý kết quả trả về
        raw_text = response.text
        print("* Gemini phản hồi:", raw_text)

        # Làm sạch chuỗi JSON
        clean_json_text = re.sub(r"```json|```", "", raw_text).strip()
        
        # Parse JSON với cơ chế fallback mạnh
        try:
            data = json.loads(clean_json_text)
        except json.JSONDecodeError:
            # Nếu JSON lỗi, thử tìm block {}
            match = re.search(r'\{.*\}', clean_json_text, re.DOTALL)
            if match:
                data = json.loads(match.group())
            else:
                # Nếu AI trả lời kiểu văn xuôi, lấy toàn bộ làm text
                data = {"full_text": clean_json_text, "keywords": []}

        full_text = data.get("full_text", "")
        keywords = data.get("keywords", [])

        # Fallback nếu full_text rỗng nhưng keywords có (hiếm)
        if not full_text and not keywords:
             return "* Không tìm thấy nội dung.", raw_text, ""

        # 5. Tạo Link tìm kiếm
        if not keywords:
            # Nếu Pro lười không rút key, tự lấy 50 ký tự đầu
            keywords = ["(Dùng văn bản gốc)"]
            search_query = full_text[:100]
        else:
            search_query = " ".join(keywords)
            
        encoded_query = urllib.parse.quote(search_query)
        google_url = f"https://www.google.com/search?q={encoded_query}"
        
        html_link = f"""
        <div style="text-align: center; padding: 20px; background-color: #f0f9ff; border-radius: 10px; border: 1px solid #cce3de;">
            <h3><span style="color: #d90429;">{', '.join(keywords)}</span></h3>
            <a href="{google_url}" target="_blank" style="
                text-decoration: none;
                background-color: #4285F4;
                color: white;
                padding: 10px 20px;
                font-size: 18px;
                border-radius: 5px;
                font-weight: bold;
                display: inline-block;
                margin-top: 10px;
            ">
                Tra cứu Google
            </a>
        """

        return full_text, ", ".join(keywords), html_link

    except Exception as e:
        error_msg = f"* Lỗi hệ thống: {str(e)}\n{traceback.format_exc()}"
        return error_msg, "Error", "Error"


# --- GIAO DIỆN GRADIO ---
with gr.Blocks(title="OCR & Tra cứu thông minh") as app:
    gr.Markdown("# Ứng dụng đọc ảnh & tra cứu tự động")
    
    with gr.Row():
        with gr.Column(scale=1):
            input_image = gr.Image(label="Tải ảnh", type="numpy")
            btn_submit = gr.Button("Bắt đầu trích xuất", variant="primary", size="lg")
        
        with gr.Column(scale=1):
            output_link = gr.HTML(label="Link tra cứu")
            output_text = gr.Textbox(label="Văn bản trích xuất (OCR)", lines=10)
            output_keywords = gr.Textbox(label="Từ khóa đề xuất", lines = 7)
            

    btn_submit.click(
        fn=process_with_gemini,
        inputs=[input_image],
        outputs=[output_text, output_keywords, output_link]
    )

if __name__ == "__main__":
    app.launch()