// NightOwls检测系统 - 前端交互脚本

// ========== 全局变量 ==========
let currentThreshold = 0.5;
let startTime = 0;

// ========== DOM元素 ==========
const uploadArea = document.getElementById('upload-area');
const uploadBtn = document.getElementById('upload-btn');
const fileInput = document.getElementById('file-input');
const thresholdInput = document.getElementById('threshold');
const thresholdValue = document.getElementById('threshold-value');
const progressContainer = document.getElementById('progress-container');
const progressFill = document.getElementById('progress-fill');
const progressText = document.getElementById('progress-text');
const resultsSection = document.getElementById('results-section');
const toast = document.getElementById('toast');

// ========== 页面加载完成 ==========
document.addEventListener('DOMContentLoaded', function() {
    initEventListeners();
    console.log('NightOwls检测系统已就绪');
});

// ========== 初始化事件监听 ==========
function initEventListeners() {
    // 阈值滑块
    thresholdInput.addEventListener('input', function() {
        currentThreshold = parseFloat(this.value);
        thresholdValue.textContent = currentThreshold.toFixed(2);
    });
    
    // 上传按钮点击
    uploadBtn.addEventListener('click', function() {
        fileInput.click();
    });
    
    // 上传区域点击
    uploadArea.addEventListener('click', function() {
        fileInput.click();
    });
    
    // 文件选择
    fileInput.addEventListener('change', function() {
        if (this.files.length > 0) {
            handleFileUpload(this.files[0]);
        }
    });
    
    // 拖拽上传
    uploadArea.addEventListener('dragover', function(e) {
        e.preventDefault();
        this.classList.add('dragover');
    });
    
    uploadArea.addEventListener('dragleave', function() {
        this.classList.remove('dragover');
    });
    
    uploadArea.addEventListener('drop', function(e) {
        e.preventDefault();
        this.classList.remove('dragover');
        
        const files = e.dataTransfer.files;
        if (files.length > 0) {
            handleFileUpload(files[0]);
        }
    });
    
    // 下载按钮
    const downloadBtn = document.getElementById('download-btn');
    if (downloadBtn) {
        downloadBtn.addEventListener('click', downloadResult);
    }
    
    // 新检测按钮
    const newDetectionBtn = document.getElementById('new-detection-btn');
    if (newDetectionBtn) {
        newDetectionBtn.addEventListener('click', resetDetection);
    }
}

// ========== 文件上传处理 ==========
function handleFileUpload(file) {
    // 验证文件类型
    const validTypes = ['image/jpeg', 'image/jpg', 'image/png', 'image/bmp'];
    if (!validTypes.includes(file.type)) {
        showToast('不支持的文件格式！请上传 JPG、PNG、JPEG 或 BMP 格式的图片', 'error');
        return;
    }
    
    // 验证文件大小 (16MB)
    const maxSize = 16 * 1024 * 1024;
    if (file.size > maxSize) {
        showToast('文件过大！最大支持 16MB', 'error');
        return;
    }
    
    // 显示进度
    showProgress();
    
    // 创建FormData
    const formData = new FormData();
    formData.append('file', file);
    formData.append('threshold', currentThreshold);
    
    // 记录开始时间
    startTime = Date.now();
    
    // 发送请求
    fetch('/upload', {
        method: 'POST',
        body: formData
    })
    .then(response => response.json())
    .then(data => {
        hideProgress();
        
        if (data.success) {
            // 计算处理时间
            const processTime = ((Date.now() - startTime) / 1000).toFixed(2);
            
            // 显示结果
            displayResults(data.data, processTime);
            showToast(data.message, 'success');
        } else {
            showToast(data.message, 'error');
        }
    })
    .catch(error => {
        hideProgress();
        console.error('上传错误:', error);
        showToast('上传失败，请检查网络连接', 'error');
    });
}

// ========== 显示进度 ==========
function showProgress() {
    progressContainer.style.display = 'block';
    resultsSection.style.display = 'none';
    
    let progress = 0;
    const interval = setInterval(() => {
        progress += 5;
        if (progress >= 95) {
            clearInterval(interval);
        }
        progressFill.style.width = progress + '%';
        progressText.textContent = `处理中... ${progress}%`;
    }, 100);
}

// ========== 隐藏进度 ==========
function hideProgress() {
    progressContainer.style.display = 'none';
    progressFill.style.width = '0%';
}

// ========== 显示检测结果 ==========
function displayResults(data, processTime) {
    // 显示结果区域
    resultsSection.style.display = 'block';
    
    // 滚动到结果区域
    resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
    
    // 更新统计信息
    document.getElementById('pedestrian-count').textContent = data.count;
    
    // 计算平均置信度
    if (data.detections.length > 0) {
        const avgConf = data.detections.reduce((sum, det) => sum + det.score, 0) / data.detections.length;
        document.getElementById('avg-confidence').textContent = (avgConf * 100).toFixed(1) + '%';
    } else {
        document.getElementById('avg-confidence').textContent = '0%';
    }
    
    document.getElementById('process-time').textContent = processTime + 's';
    
    // 显示图片
    document.getElementById('original-image').src = data.original_image;
    document.getElementById('result-image').src = data.result_image;
    
    // 存储结果图片URL用于下载
    resultsSection.dataset.resultImage = data.result_image;
    
    // 填充检测详情表格
    const tbody = document.getElementById('detection-tbody');
    tbody.innerHTML = '';
    
    if (data.detections.length === 0) {
        tbody.innerHTML = '<tr><td colspan="4" style="text-align: center; color: #7f8c8d;">未检测到行人</td></tr>';
    } else {
        data.detections.forEach((det, index) => {
            const row = document.createElement('tr');
            const [x1, y1, x2, y2] = det.box;
            const w = x2 - x1;
            const h = y2 - y1;
            
            row.innerHTML = `
                <td>${index + 1}</td>
                <td><span style="color: #2ecc71; font-weight: bold;">${det.label}</span></td>
                <td><span style="color: #3498db; font-weight: bold;">${(det.score * 100).toFixed(1)}%</span></td>
                <td>(${x1}, ${y1}, ${w}, ${h})</td>
            `;
            
            tbody.appendChild(row);
        });
    }
}

// ========== 下载结果图片 ==========
function downloadResult() {
    const resultImage = resultsSection.dataset.resultImage;
    if (!resultImage) {
        showToast('没有可下载的结果', 'warning');
        return;
    }
    
    // 创建下载链接
    const link = document.createElement('a');
    link.href = resultImage;
    link.download = 'nightowls_detection_result.jpg';
    link.click();
    
    showToast('开始下载结果图片', 'success');
}

// ========== 重置检测 ==========
function resetDetection() {
    // 隐藏结果
    resultsSection.style.display = 'none';
    
    // 重置文件输入
    fileInput.value = '';
    
    // 滚动到顶部
    window.scrollTo({ top: 0, behavior: 'smooth' });
    
    showToast('已重置，可以上传新图片', 'success');
}

// ========== 显示提示消息 ==========
function showToast(message, type = 'success') {
    toast.textContent = message;
    toast.className = 'toast ' + type + ' show';
    
    // 3秒后自动隐藏
    setTimeout(() => {
        toast.classList.remove('show');
    }, 3000);
}

// ========== 工具函数 ==========

// 格式化文件大小
function formatFileSize(bytes) {
    if (bytes === 0) return '0 Bytes';
    
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    
    return Math.round(bytes / Math.pow(k, i) * 100) / 100 + ' ' + sizes[i];
}

// 验证图片文件
function isValidImage(file) {
    const validTypes = ['image/jpeg', 'image/jpg', 'image/png', 'image/bmp'];
    return validTypes.includes(file.type);
}

// ========== 键盘快捷键 ==========
document.addEventListener('keydown', function(e) {
    // Ctrl + O: 打开文件选择
    if (e.ctrlKey && e.key === 'o') {
        e.preventDefault();
        fileInput.click();
    }
    
    // Ctrl + R: 重置检测
    if (e.ctrlKey && e.key === 'r' && resultsSection.style.display !== 'none') {
        e.preventDefault();
        resetDetection();
    }
    
    // Ctrl + S: 下载结果
    if (e.ctrlKey && e.key === 's' && resultsSection.style.display !== 'none') {
        e.preventDefault();
        downloadResult();
    }
});

// ========== 日志输出 ==========
console.log('🌙 NightOwls检测系统已加载');
console.log('快捷键提示:');
console.log('  Ctrl + O: 打开文件选择');
console.log('  Ctrl + R: 重置检测');
console.log('  Ctrl + S: 下载结果');
