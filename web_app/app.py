#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Flask Web应用 - NightOwls夜间行人检测系统
提供友好的可视化交互界面
"""

import os
import sys
from pathlib import Path
from datetime import datetime
from werkzeug.utils import secure_filename

from flask import Flask, render_template, request, jsonify, send_from_directory, url_for

# 添加项目路径
current_dir = Path(__file__).parent
project_root = current_dir.parent
sys.path.insert(0, str(project_root))

from detector import create_detector

# 创建Flask应用
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 最大16MB
app.config['UPLOAD_FOLDER'] = current_dir / 'static' / 'uploads'
app.config['RESULT_FOLDER'] = current_dir / 'static' / 'results'
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg', 'bmp'}

# 确保目录存在
app.config['UPLOAD_FOLDER'].mkdir(parents=True, exist_ok=True)
app.config['RESULT_FOLDER'].mkdir(parents=True, exist_ok=True)

# 全局检测器(延迟初始化)
detector = None
detector_config = {
    'threshold': 0.5,
    'config_path': str(project_root / 'configs' / 'ppyoloe_plus_crn_m_80e_nightowls.yml'),
    'weights_path': str(project_root / 'weights' / 'ppyoloe_plus_crn_m_80e_coco.pdparams')
}


def allowed_file(filename):
    """检查文件扩展名是否允许"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']


def init_detector():
    """初始化检测器"""
    global detector
    if detector is None:
        try:
            print("[信息] 正在初始化检测器...")
            detector = create_detector(
                config_path=detector_config['config_path'],
                weights_path=detector_config['weights_path'],
                threshold=detector_config['threshold']
            )
            print("[成功] 检测器初始化完成")
            return True
        except Exception as e:
            print(f"[错误] 检测器初始化失败: {e}")
            import traceback
            traceback.print_exc()
            return False
    return True


# 启动时预初始化检测器
def preinit_detector():
    """预初始化检测器，避免第一次请求时初始化"""
    print("\n[系统] 预初始化检测器...")
    if init_detector():
        print("[系统] 检测器预初始化成功\n")
    else:
        print("[警告] 检测器预初始化失败，将在首次使用时重试\n")


@app.route('/')
def index():
    """主页"""
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload_file():
    """
    上传图片并进行检测
    
    Returns:
        JSON: {
            'success': bool,
            'message': str,
            'data': {
                'original_image': str,  # 原图URL
                'result_image': str,    # 结果图URL
                'detections': [...]     # 检测结果
            }
        }
    """
    # 检查文件
    if 'file' not in request.files:
        return jsonify({
            'success': False,
            'message': '没有上传文件'
        })
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({
            'success': False,
            'message': '未选择文件'
        })
    
    if not allowed_file(file.filename):
        return jsonify({
            'success': False,
            'message': f'不支持的文件格式,仅支持: {", ".join(app.config["ALLOWED_EXTENSIONS"])}'
        })
    
    try:
        # 初始化检测器
        if not init_detector():
            return jsonify({
                'success': False,
                'message': '检测器初始化失败,请检查模型文件'
            })
        
        # 保存上传的文件
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        unique_filename = f"{timestamp}_{filename}"
        upload_path = app.config['UPLOAD_FOLDER'] / unique_filename
        file.save(str(upload_path))
        
        # 执行检测
        result_filename = f"result_{unique_filename}"
        result_path = app.config['RESULT_FOLDER'] / result_filename
        
        # 获取阈值参数
        threshold = float(request.form.get('threshold', 0.5))
        detector.set_threshold(threshold)
        
        # 检测
        results = detector.detect_image(
            str(upload_path),
            str(result_path),
            visualize=True
        )
        
        # 构建响应
        return jsonify({
            'success': True,
            'message': f'检测完成! 发现 {results["count"]} 个行人',
            'data': {
                'original_image': url_for('static', filename=f'uploads/{unique_filename}'),
                'result_image': url_for('static', filename=f'results/{result_filename}'),
                'count': results['count'],
                'detections': [
                    {
                        'box': box,
                        'score': score,
                        'label': label
                    }
                    for box, score, label in zip(results['boxes'], results['scores'], results['labels'])
                ]
            }
        })
    
    except Exception as e:
        import traceback
        error_detail = traceback.format_exc()
        print(f"[错误] 检测失败: {e}")
        print(error_detail)
        return jsonify({
            'success': False,
            'message': f'检测失败: {str(e)}',
            'error_detail': error_detail if app.debug else None
        })


@app.route('/config', methods=['GET', 'POST'])
def config():
    """配置页面"""
    if request.method == 'POST':
        # 更新配置
        data = request.get_json()
        
        if 'threshold' in data:
            detector_config['threshold'] = float(data['threshold'])
            if detector:
                detector.set_threshold(detector_config['threshold'])
        
        if 'config_path' in data:
            detector_config['config_path'] = data['config_path']
        
        if 'weights_path' in data:
            detector_config['weights_path'] = data['weights_path']
        
        return jsonify({
            'success': True,
            'message': '配置已更新',
            'config': detector_config
        })
    else:
        # 获取配置
        return jsonify({
            'success': True,
            'config': detector_config
        })


@app.route('/history')
def history():
    """历史记录页面"""
    # 获取上传和结果文件列表
    uploads = []
    results = []
    
    if app.config['UPLOAD_FOLDER'].exists():
        uploads = sorted(
            [f.name for f in app.config['UPLOAD_FOLDER'].iterdir() if f.is_file()],
            reverse=True
        )[:20]  # 最近20个
    
    if app.config['RESULT_FOLDER'].exists():
        results = sorted(
            [f.name for f in app.config['RESULT_FOLDER'].iterdir() if f.is_file()],
            reverse=True
        )[:20]
    
    return render_template('history.html', uploads=uploads, results=results)


@app.route('/clear_history', methods=['POST'])
def clear_history():
    """清除历史记录"""
    try:
        # 清除上传文件
        for file in app.config['UPLOAD_FOLDER'].iterdir():
            if file.is_file():
                file.unlink()
        
        # 清除结果文件
        for file in app.config['RESULT_FOLDER'].iterdir():
            if file.is_file():
                file.unlink()
        
        return jsonify({
            'success': True,
            'message': '历史记录已清除'
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'清除失败: {str(e)}'
        })


@app.route('/about')
def about():
    """关于页面"""
    return render_template('about.html')


@app.errorhandler(413)
def request_entity_too_large(error):
    """文件过大错误处理"""
    return jsonify({
        'success': False,
        'message': '文件过大,最大支持16MB'
    }), 413


@app.errorhandler(404)
def not_found(error):
    """404错误处理"""
    return render_template('404.html'), 404


@app.errorhandler(500)
def internal_error(error):
    """500错误处理"""
    return jsonify({
        'success': False,
        'message': '服务器内部错误'
    }), 500


if __name__ == '__main__':
    print("="*60)
    print(" NightOwls夜间行人检测系统 - Web界面")
    print("="*60)
    print()
    
    # 预初始化检测器（避免第一次上传失败）
    preinit_detector()
    
    print("启动Flask服务器...")
    print("访问地址: http://localhost:5000")
    print()
    print("按 Ctrl+C 停止服务器")
    print("="*60)
    
    # 运行应用
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=True,
        use_reloader=False  # 禁用重载器避免重复初始化
    )
