// Enhanced Attendance Functionality

// DOM Elements
let videoElement;
let captureButton;
let restartButton;
let loadingIndicator;
let resultContainer;
let selectedMethod = 'sface';
let capturedImages = [];
let isProcessing = false;
let isStreamActive = false;
let stream = null;
let detectionInterval = null;

// Initialization
document.addEventListener('DOMContentLoaded', function() {
    initializeElements();
    setupEventListeners();
    initializeCamera();
});

// Initialize DOM Elements
function initializeElements() {
    videoElement = document.getElementById('camera-feed');
    captureButton = document.getElementById('start-attendance');
    restartButton = document.getElementById('new-attendance');
    loadingIndicator = document.getElementById('processPopup');
    resultContainer = document.getElementById('attendance-result');
}

// Setup Event Listeners
function setupEventListeners() {
    // Camera buttons
    const startCameraBtn = document.getElementById('start-camera');
    if (startCameraBtn) {
        startCameraBtn.addEventListener('click', initializeCamera);
    }
    
    if (captureButton) {
        captureButton.addEventListener('click', captureAndProcess);
    }
    
    if (restartButton) {
        restartButton.addEventListener('click', restartAttendance);
    }

    // Setup method selection cards
    setupMethodCards();
}

// Setup Method Selection Cards
function setupMethodCards() {
    const methodCards = document.querySelectorAll('.method-card');
    
    if (methodCards.length === 0) return;
    
    // Add click event to all method cards
    methodCards.forEach(card => {
        card.addEventListener('click', function() {
            // Remove active class from all cards
            methodCards.forEach(c => c.classList.remove('active'));
            
            // Add active class to clicked card
            this.classList.add('active');
            
            // Get method from data attribute
            const method = this.getAttribute('data-method');
            selectedMethod = method;
            
            // Update hidden input if exists
            const hiddenInput = document.getElementById('selected-method');
            if (hiddenInput) {
                hiddenInput.value = method;
            }
            
            // Update method info display
            updateMethodInfoDisplay(method);
        });
    });
    
    // Set initial active card
    const initialMethod = document.getElementById('selected-method')?.value || 'sface';
    selectedMethod = initialMethod;
    
    const initialCard = document.querySelector(`.method-card[data-method="${initialMethod}"]`);
    
    if (initialCard) {
        initialCard.classList.add('active');
        updateMethodInfoDisplay(initialMethod);
    } else {
        // Activate first card if no card matches the initial method
        const firstCard = methodCards[0];
        if (firstCard) {
            firstCard.classList.add('active');
            const firstMethod = firstCard.getAttribute('data-method');
            selectedMethod = firstMethod;
            updateMethodInfoDisplay(firstMethod);
            
            // Update hidden input
            const hiddenInput = document.getElementById('selected-method');
            if (hiddenInput) {
                hiddenInput.value = firstMethod;
            }
        }
    }
}

// Update Method Info Display
function updateMethodInfoDisplay(method) {
    const methodInfoContent = document.getElementById('method-info-content');
    if (!methodInfoContent) return;
    
    let title, description, accuracy, speed, reliability, accuracyClass, speedClass, reliabilityClass;
    
    switch(method) {
        case 'sface':
            title = 'SFace (Deep Learning)';
            description = 'Sử dụng mạng neural convolutional (CNN) để trích xuất đặc trưng khuôn mặt và so sánh cosine similarity.';
            accuracy = 'Rất cao';
            speed = 'Nhanh';
            reliability = 'Ổn định';
            accuracyClass = 'high';
            speedClass = 'high';
            reliabilityClass = 'high';
            break;
        case 'knn':
            title = 'K-Nearest Neighbors (KNN)';
            description = 'Sử dụng thuật toán K láng giềng gần nhất, phân loại dựa trên khoảng cách.';
            accuracy = 'Trung bình';
            speed = 'Nhanh';
            reliability = 'Phụ thuộc dữ liệu';
            accuracyClass = 'medium';
            speedClass = 'high';
            reliabilityClass = 'medium';
            break;
        case 'svm':
            title = 'Support Vector Machine (SVM)';
            description = 'Sử dụng thuật toán phân loại tìm siêu phẳng tối ưu phân tách các lớp.';
            accuracy = 'Cao';
            speed = 'Trung bình';
            reliability = 'Khá ổn định';
            accuracyClass = 'high';
            speedClass = 'medium';
            reliabilityClass = 'high';
            break;
        case 'ensemble':
            title = 'Ensemble (KNN + SVM)';
            description = 'Kết hợp KNN và SVM, lấy điểm mạnh của cả hai thuật toán.';
            accuracy = 'Cao hơn';
            speed = 'Chậm hơn';
            reliability = 'Rất ổn định';
            accuracyClass = 'high';
            speedClass = 'medium';
            reliabilityClass = 'high';
            break;
        default:
            title = 'Phương pháp không xác định';
            description = 'Không có thông tin.';
            accuracy = 'N/A';
            speed = 'N/A';
            reliability = 'N/A';
            accuracyClass = '';
            speedClass = '';
            reliabilityClass = '';
    }
    
    methodInfoContent.innerHTML = `
        <div class="method-info-name">${title}</div>
        <div class="method-info-description">
            ${description}
        </div>
        <div class="method-info-metrics">
            <div class="info-metric">
                <div class="info-metric-label">Độ chính xác:</div>
                <div class="info-metric-value ${accuracyClass}">${accuracy}</div>
            </div>
            <div class="info-metric">
                <div class="info-metric-label">Tốc độ:</div>
                <div class="info-metric-value ${speedClass}">${speed}</div>
            </div>
            <div class="info-metric">
                <div class="info-metric-label">Độ tin cậy:</div>
                <div class="info-metric-value ${reliabilityClass}">${reliability}</div>
            </div>
        </div>
    `;
}

// Initialize Camera
function initializeCamera() {
    if (!videoElement) return;
    
    if (isStreamActive && stream) {
        stopStream();
    }
    
    // Update UI
    const cameraStatus = document.getElementById('camera-status');
    if (cameraStatus) {
        cameraStatus.style.display = 'flex';
        cameraStatus.innerHTML = `
            <i class="fas fa-spinner fa-spin"></i>
            <span>Đang kết nối camera...</span>
        `;
    }
    
    // Update progress
    updateProgress(10, 'Đang kết nối camera...');
    
    // Access the webcam
    navigator.mediaDevices.getUserMedia({ 
        video: {
            width: { ideal: 1280 },
            height: { ideal: 720 },
            facingMode: "user"
        },
        audio: false 
    })
    .then(function(mediaStream) {
        stream = mediaStream;
        videoElement.srcObject = mediaStream;
        
        videoElement.onloadedmetadata = function(e) {
            videoElement.play();
            isStreamActive = true;
            
            // Hide camera status
            if (cameraStatus) {
                cameraStatus.style.display = 'none';
            }
            
            // Update progress
            updateProgress(30, 'Camera đã sẵn sàng');
            
            // Enable capture button
            if (captureButton) {
                captureButton.disabled = false;
            }
            
            // Hide start camera button
            const startCameraBtn = document.getElementById('start-camera');
            if (startCameraBtn) {
                startCameraBtn.style.display = 'none';
            }
            
            // Start face detection visualization
            startFaceDetection();
        };
    })
    .catch(function(err) {
        console.error("Error accessing camera: ", err);
        showNotification('Lỗi khi truy cập camera. Vui lòng kiểm tra quyền truy cập và thử lại.', 'error');
        
        // Update status
        if (cameraStatus) {
            cameraStatus.innerHTML = `
                <i class="fas fa-video-slash"></i>
                <span>Không thể kết nối camera</span>
            `;
        }
        
        // Update progress
        updateProgress(0, 'Lỗi camera');
    });
}

// Stop the media stream
function stopStream() {
    if (stream) {
        stream.getTracks().forEach(track => track.stop());
        stream = null;
        isStreamActive = false;
    }
    
    if (detectionInterval) {
        clearInterval(detectionInterval);
        detectionInterval = null;
    }
    
    if (videoElement) {
        videoElement.srcObject = null;
    }
    
    // Update UI
    const cameraStatus = document.getElementById('camera-status');
    if (cameraStatus) {
        cameraStatus.style.display = 'flex';
        cameraStatus.innerHTML = `
            <i class="fas fa-video-slash"></i>
            <span>Camera đã tắt</span>
        `;
    }
    
    // Show start camera button
    const startCameraBtn = document.getElementById('start-camera');
    if (startCameraBtn) {
        startCameraBtn.style.display = 'inline-flex';
    }
    
    // Disable capture button
    if (captureButton) {
        captureButton.disabled = true;
    }
}

// Start face detection animation
function startFaceDetection() {
    if (detectionInterval) {
        clearInterval(detectionInterval);
    }
    
    const recognitionOverlay = document.getElementById('recognition-overlay');
    if (!recognitionOverlay) return;
    
    detectionInterval = setInterval(() => {
        // Simulate face detection visually
        recognitionOverlay.innerHTML = '';
        
        // Create a face detection rectangle that moves around slightly
        const rect = document.createElement('div');
        rect.className = 'face-rect';
        rect.style.position = 'absolute';
        rect.style.border = '2px solid rgba(67, 97, 238, 0.7)';
        rect.style.borderRadius = '50%';
        
        // Random slight movement to simulate detection
        const top = 25 + Math.random() * 10;
        const left = 35 + Math.random() * 10;
        
        rect.style.top = `${top}%`;
        rect.style.left = `${left}%`;
        rect.style.width = `${30 + Math.random() * 5}%`;
        rect.style.height = `${40 + Math.random() * 5}%`;
        
        recognitionOverlay.appendChild(rect);
    }, 1000);
}

// Update progress bar and text
function updateProgress(percent, message) {
    const progressBar = document.querySelector('.progress-value');
    const progressText = document.querySelector('.progress-text');
    
    if (progressBar) {
        progressBar.style.width = `${percent}%`;
    }
    
    if (progressText) {
        progressText.textContent = message;
    }
}

// Capture and Process
function captureAndProcess() {
    if (isProcessing || !isStreamActive) return;
    
    isProcessing = true;
    
    // Hide any previous error messages
    const statusMessage = document.getElementById('attendance-status');
    if (statusMessage) {
        statusMessage.style.display = 'none';
    }
    
    showProcessing(true, 'Đang chụp ảnh', 'Vui lòng giữ nguyên vị trí khuôn mặt...');
    updateProgress(50, 'Đang chụp ảnh và xử lý...');
    
    // Capture image from video
    const canvas = document.createElement('canvas');
    canvas.width = videoElement.videoWidth;
    canvas.height = videoElement.videoHeight;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(videoElement, 0, 0, canvas.width, canvas.height);
    
    // Get image as base64
    const imageData = canvas.toDataURL('image/jpeg');
    capturedImages = [imageData]; // Only use the most recent image
    
    // Visual feedback for capture
    const flashElement = document.createElement('div');
    flashElement.className = 'camera-flash';
    document.body.appendChild(flashElement);
    
    // Remove flash after animation
    setTimeout(() => {
        document.body.removeChild(flashElement);
        
        // Process attendance after a short delay for better UX
        setTimeout(() => {
            processAttendance();
        }, 500);
    }, 500);
}

// Process Attendance
function processAttendance() {
    if (capturedImages.length === 0) {
        showProcessing(false);
        isProcessing = false;
        showNotification('Không có hình ảnh để xử lý', 'error');
        updateProgress(0, 'Lỗi: Không có hình ảnh');
        return;
    }
    
    // Update progress and processing message
    updateProgress(70, 'Đang nhận diện khuôn mặt...');
    updateProcessingProgress(70);
    showProcessing(true, 'Đang nhận diện', 'Hệ thống đang xác minh danh tính...');
    
    // Get selected method from hidden input
    const method = document.getElementById('selected-method')?.value || selectedMethod;
    
    // Send to API
    fetch('/api/take-attendance', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json'
        },
        body: JSON.stringify({
            images: capturedImages,
            method: method
        })
    })
    .then(response => response.json())
    .then(data => {
        showProcessing(false);
        
        if (data.success) {
            // Update progress
            updateProgress(100, 'Hoàn thành!');
            
            // Display attendance result
            displayAttendanceResult(data);
            showNotification(data.message, 'success');
            
            // Stop the camera
            stopStream();
            
            // Show the attendance result
            if (resultContainer) {
                resultContainer.style.display = 'block';
            }
        } else {
            showNotification(data.message, 'error');
            updateProgress(0, 'Lỗi: ' + data.message);
            
            // Show status message
            const statusMessage = document.getElementById('attendance-status');
            if (statusMessage) {
                statusMessage.className = 'status-message error';
                statusMessage.textContent = data.message;
                statusMessage.style.display = 'block';
            }
        }
        
        isProcessing = false;
    })
    .catch(error => {
        console.error('Error:', error);
        showProcessing(false);
        isProcessing = false;
        showNotification('Lỗi khi xử lý điểm danh. Vui lòng thử lại.', 'error');
        updateProgress(0, 'Lỗi kết nối');
    });
}

// Display Attendance Result
function displayAttendanceResult(data) {
    if (!resultContainer) return;
    
    const employee = data.employee;
    
    // Set employee details
    document.getElementById('employee-name').textContent = employee.name;
    document.getElementById('attendance-date').textContent = employee.date || new Date().toLocaleDateString('vi-VN');
    document.getElementById('attendance-time').textContent = employee.time || new Date().toLocaleTimeString('vi-VN');
    document.getElementById('recognition-method').textContent = getMethodDisplayName(employee.method);
    
    // Show the result container
    resultContainer.style.display = 'block';
}

// Get display name for method
function getMethodDisplayName(method) {
    switch(method) {
        case 'sface': return 'SFace (Deep Learning)';
        case 'knn': return 'K-Nearest Neighbors (KNN)';
        case 'svm': return 'Support Vector Machine (SVM)';
        case 'ensemble': return 'Ensemble (KNN + SVM)';
        default: return method;
    }
}

// Restart Attendance Process
function restartAttendance() {
    // Hide results
    if (resultContainer) {
        resultContainer.style.display = 'none';
    }
    
    // Reset progress
    updateProgress(0, 'Chưa bắt đầu');
    
    // Reset images
    capturedImages = [];
    
    // Hide status messages
    const statusMessage = document.getElementById('attendance-status');
    if (statusMessage) {
        statusMessage.style.display = 'none';
        statusMessage.textContent = '';
    }
    
    // Initialize camera
    initializeCamera();
}

// Show/Hide Processing Popup
function showProcessing(show, title = 'Đang xử lý', message = 'Vui lòng đợi trong giây lát...') {
    if (!loadingIndicator) return;
    
    const processTitle = document.getElementById('processTitle');
    const processMessage = document.getElementById('processMessage');
    const processProgress = document.getElementById('processProgress');
    
    if (processTitle) processTitle.textContent = title;
    if (processMessage) processMessage.textContent = message;
    if (processProgress) processProgress.style.width = '0%';
    
    if (show) {
        loadingIndicator.classList.add('show');
        // Start animation
        let progress = 0;
        const interval = setInterval(() => {
            if (progress < 90) {
                progress += 5;
                if (processProgress) processProgress.style.width = `${progress}%`;
            } else {
                clearInterval(interval);
            }
        }, 300);
    } else {
        loadingIndicator.classList.remove('show');
    }
}

// Update processing progress
function updateProcessingProgress(percent) {
    const processProgress = document.getElementById('processProgress');
    if (processProgress) {
        processProgress.style.width = `${percent}%`;
    }
}

// Show Notification
function showNotification(message, type = 'info') {
    // Create notification container if it doesn't exist
    let notificationContainer = document.getElementById('notification-container');
    if (!notificationContainer) {
        notificationContainer = document.createElement('div');
        notificationContainer.id = 'notification-container';
        notificationContainer.style.position = 'fixed';
        notificationContainer.style.top = '20px';
        notificationContainer.style.right = '20px';
        notificationContainer.style.zIndex = '9999';
        notificationContainer.style.maxWidth = '300px';
        document.body.appendChild(notificationContainer);
    }
    
    // Create notification
    const notification = document.createElement('div');
    notification.style.backgroundColor = type === 'success' ? '#06d6a0' : type === 'error' ? '#ef476f' : '#4361ee';
    notification.style.color = 'white';
    notification.style.padding = '12px 16px';
    notification.style.marginBottom = '10px';
    notification.style.borderRadius = '6px';
    notification.style.boxShadow = '0 4px 6px rgba(0, 0, 0, 0.1)';
    notification.style.display = 'flex';
    notification.style.alignItems = 'center';
    notification.style.animation = 'slideInUp 0.3s ease-out forwards';
    
    // Icon
    const icon = document.createElement('i');
    icon.className = `fas fa-${type === 'success' ? 'check-circle' : type === 'error' ? 'exclamation-circle' : 'info-circle'}`;
    icon.style.marginRight = '10px';
    icon.style.fontSize = '1.25rem';
    
    // Message
    const messageElement = document.createElement('div');
    messageElement.textContent = message;
    messageElement.style.flex = '1';
    
    // Add to notification
    notification.appendChild(icon);
    notification.appendChild(messageElement);
    
    // Add to container
    notificationContainer.appendChild(notification);
    
    // Remove after timeout
    setTimeout(() => {
        notification.style.animation = 'fadeOut 0.3s ease-out forwards';
        setTimeout(() => {
            if (notification.parentNode) {
                notification.parentNode.removeChild(notification);
            }
        }, 300);
    }, 5000);
}

// Add animation styles
const style = document.createElement('style');
style.textContent = `
    @keyframes slideInUp {
        from { transform: translateY(20px); opacity: 0; }
        to { transform: translateY(0); opacity: 1; }
    }
    
    @keyframes fadeOut {
        from { opacity: 1; }
        to { opacity: 0; }
    }
`;
document.head.appendChild(style);