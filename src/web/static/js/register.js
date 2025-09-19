document.addEventListener('DOMContentLoaded', function() {
    // Elements
    const cameraFeed = document.getElementById('camera-feed');
    const cameraCanvas = document.getElementById('camera-canvas');
    const startCameraBtn = document.getElementById('start-camera');
    const startCaptureBtn = document.getElementById('start-capture');
    const submitRegistrationBtn = document.getElementById('submit-registration');
    const employeeNameInput = document.getElementById('employee-name');
    const imagePreviews = document.getElementById('image-previews');
    const captureStatus = document.getElementById('capture-status');
    const progressBar = document.querySelector('.progress-value');
    
    // Add ML model training option
    const formSection = document.querySelector('.form-section');
    
    const trainMLContainer = document.createElement('div');
    trainMLContainer.className = 'form-checkbox';
    trainMLContainer.innerHTML = `
        <label for="train-ml">
            <input type="checkbox" id="train-ml" checked>
            Huấn luyện mô hình ML sau khi đăng ký (KNN & SVM)
        </label>
        <p class="form-help">Chọn tùy chọn này để tự động huấn luyện lại các mô hình Machine Learning sau khi đăng ký nhân viên mới.</p>
    `;
    
    formSection.appendChild(trainMLContainer);
    
    // Add styles
    const style = document.createElement('style');
    style.textContent = `
        .form-checkbox {
            margin-top: 15px;
        }
        
        .form-checkbox label {
            display: flex;
            align-items: center;
            cursor: pointer;
        }
        
        .form-checkbox input[type="checkbox"] {
            margin-right: 8px;
        }
        
        .form-help {
            margin-top: 5px;
            font-size: 12px;
            color: #666;
        }
    `;
    document.head.appendChild(style);
    
    let stream = null;
    let capturing = false;
    let capturedImages = [];
    let captureCount = 0;
    const totalCaptures = 30;
    const captureInterval = 300; // ms
    
    // Initialize state
    updateProgress(0);
    
    // Event Listeners
    startCameraBtn.addEventListener('click', initCamera);
    startCaptureBtn.addEventListener('click', startCapturing);
    submitRegistrationBtn.addEventListener('click', submitRegistration);
    
    // Initialize camera
    async function initCamera() {
        try {
            stream = await navigator.mediaDevices.getUserMedia({ 
                video: { 
                    width: { ideal: 1280 },
                    height: { ideal: 720 },
                    facingMode: 'user'
                },
                audio: false 
            });
            
            cameraFeed.srcObject = stream;
            startCameraBtn.disabled = true;
            startCaptureBtn.disabled = false;
            
            captureStatus.textContent = 'Camera đã sẵn sàng. Nhìn thẳng vào camera và nhấn "Chụp Ảnh"';
        } catch (err) {
            console.error('Lỗi khi truy cập camera:', err);
            captureStatus.textContent = 'Không thể truy cập camera. Vui lòng kiểm tra quyền truy cập.';
        }
    }
    
    // Process popup elements
    const processPopup = document.getElementById('processPopup');
    const processTitle = document.getElementById('processTitle');
    const processMessage = document.getElementById('processMessage');
    const processProgress = document.getElementById('processProgress');
    
    // Face positioning guidance
    const positionSequence = [
        { position: 'center', message: 'Nhìn thẳng vào camera', count: 6 },
        { position: 'left', message: 'Nghiêng đầu sang TRÁI một chút', count: 6 },
        { position: 'right', message: 'Nghiêng đầu sang PHẢI một chút', count: 6 },
        { position: 'up', message: 'Ngẩng đầu lên TRÊN một chút', count: 6 },
        { position: 'down', message: 'Cúi đầu xuống DƯỚI một chút', count: 6 }
    ];
    let currentPositionIndex = 0;
    let positionCaptureCount = 0;
    
    // Show process popup
    function showProcessPopup(title, message, progress = 0) {
        processTitle.textContent = title;
        processMessage.textContent = message;
        processProgress.style.width = `${progress}%`;
        processPopup.classList.add('active');
    }
    
    // Hide process popup
    function hideProcessPopup() {
        processPopup.classList.remove('active');
    }
    
    // Update process popup
    function updateProcessPopup(title = null, message = null, progress = null) {
        if (title) processTitle.textContent = title;
        if (message) processMessage.textContent = message;
        if (progress !== null) processProgress.style.width = `${progress}%`;
    }
    
    // Get current position instruction
    function getCurrentPositionInstruction() {
        return positionSequence[currentPositionIndex];
    }
    
    // Move to next position
    function moveToNextPosition() {
        currentPositionIndex++;
        positionCaptureCount = 0;
    }
    
    // Update camera overlay with position guidance
    const positionIndicator = document.getElementById('position-indicator');
    const positionCount = document.getElementById('position-count');
    const directionArrows = {
        left: document.getElementById('direction-arrow-left'),
        right: document.getElementById('direction-arrow-right'),
        up: document.getElementById('direction-arrow-up'),
        down: document.getElementById('direction-arrow-down')
    };

    function updatePositionGuidance() {
        const currentPosition = getCurrentPositionInstruction();
        const overlayElement = document.querySelector('.face-guide');
        
        // Reset all position classes
        overlayElement.classList.remove('position-center', 'position-left', 'position-right', 'position-up', 'position-down');
        
        // Add current position class
        overlayElement.classList.add(`position-${currentPosition.position}`);
        
        // Update text instruction
        positionIndicator.textContent = currentPosition.message;
        
        // Update position count
        positionCount.textContent = `${positionCaptureCount}/${currentPosition.count}`;
        
        // Hide all direction arrows first
        Object.values(directionArrows).forEach(arrow => arrow.style.display = 'none');
        
        // Show only the relevant direction arrow
        if (currentPosition.position !== 'center') {
            directionArrows[currentPosition.position].style.display = 'block';
        }
        
        return currentPosition;
    }
    
    // Start capturing images
    function startCapturing() {
        if (!stream) return;
        
        // Check if employee name is provided
        if (!employeeNameInput.value.trim()) {
            captureStatus.textContent = 'Vui lòng nhập tên nhân viên trước khi chụp ảnh.';
            return;
        }
        
        // Reset state
        capturedImages = [];
        captureCount = 0;
        currentPositionIndex = 0;
        positionCaptureCount = 0;
        imagePreviews.innerHTML = '';
        updateProgress(0);
        
        capturing = true;
        startCaptureBtn.disabled = true;
        
        // Initialize position guidance - directly on camera, no popup
        updatePositionGuidance();
        
        // Start capture loop
        captureLoop();
    }
    
    // Capture loop
    function captureLoop() {
        if (!capturing || captureCount >= totalCaptures) {
            finishCapturing();
            return;
        }
        
        const currentPosition = getCurrentPositionInstruction();
        
        // Check if we need to move to the next position
        if (positionCaptureCount >= currentPosition.count) {
            moveToNextPosition();
            updatePositionGuidance();
            
            // Add a small delay to allow user to adjust position
            setTimeout(captureLoop, 1500);
            return;
        }
        
        captureImage();
        captureCount++;
        positionCaptureCount++;
        const progress = (captureCount / totalCaptures) * 100;
        updateProgress(progress);
        
        // Update position count indicator
        positionCount.textContent = `${positionCaptureCount}/${currentPosition.count}`;
        
        // Schedule next capture
        setTimeout(captureLoop, captureInterval);
    }
    
    // Capture a single image
    function captureImage() {
        const context = cameraCanvas.getContext('2d');
        
        // Set canvas dimensions to match video
        cameraCanvas.width = cameraFeed.videoWidth;
        cameraCanvas.height = cameraFeed.videoHeight;
        
        // Draw the current video frame to the canvas
        context.drawImage(cameraFeed, 0, 0, cameraCanvas.width, cameraCanvas.height);
        
        // Convert to base64
        const imageData = cameraCanvas.toDataURL('image/jpeg');
        capturedImages.push(imageData);
        
        // Add to preview
        addImagePreview(imageData);
        
        captureStatus.textContent = `Đã chụp ${captureCount}/${totalCaptures} ảnh...`;
    }
    
    // Finish capturing
    function finishCapturing() {
        capturing = false;
        captureStatus.textContent = `Đã chụp ${captureCount} ảnh. Nhấn "Đăng Ký" để tiếp tục.`;
        submitRegistrationBtn.disabled = false;
        
        // Update process popup
        updateProcessPopup(
            "Chụp ảnh hoàn tất", 
            "Đã thu thập đủ dữ liệu khuôn mặt. Bạn có thể kiểm tra các ảnh và nhấn 'Đăng Ký' để hoàn tất.",
            100
        );
        
        // Hide popup after a delay
        setTimeout(hideProcessPopup, 1500);
    }
    
    // Add image to preview grid
    function addImagePreview(imageData) {
        const img = document.createElement('img');
        img.src = imageData;
        img.alt = `Captured Image ${captureCount}`;
        imagePreviews.appendChild(img);
    }
    
    // Update progress bar
    function updateProgress(percent) {
        progressBar.style.width = `${percent}%`;
    }
    
    // Submit registration
    async function submitRegistration() {
        if (capturedImages.length === 0) {
            captureStatus.textContent = 'Không có ảnh để đăng ký. Vui lòng chụp ảnh trước.';
            return;
        }
        
        const employeeName = employeeNameInput.value.trim();
        if (!employeeName) {
            captureStatus.textContent = 'Vui lòng nhập tên nhân viên.';
            return;
        }
        
        // Get ML training preference
        const trainML = document.getElementById('train-ml').checked;
        
        captureStatus.textContent = 'Đang đăng ký nhân viên...';
        submitRegistrationBtn.disabled = true;
        
        // Show processing popup
        showProcessPopup(
            "Đang xử lý dữ liệu khuôn mặt", 
            "Hệ thống đang phân tích và lưu trữ dữ liệu khuôn mặt vào cơ sở dữ liệu. Quá trình này sẽ mất vài giây.",
            50
        );
        
        try {
            const response = await fetch('/api/register', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({
                    name: employeeName,
                    images: capturedImages,
                    train_ml: trainML
                })
            });
            
            const data = await response.json();
            
            if (data.success) {
                // Update popup for success
                updateProcessPopup(
                    "Đăng ký thành công!", 
                    `Đã thêm nhân viên ${employeeName} vào hệ thống. ${trainML ? 'Các mô hình ML đã được huấn luyện lại.' : ''}`,
                    100
                );
                
                captureStatus.textContent = data.message;
                setTimeout(() => {
                    // Reset form after successful registration
                    employeeNameInput.value = '';
                    imagePreviews.innerHTML = '';
                    capturedImages = [];
                    captureCount = 0;
                    updateProgress(0);
                    
                    // Option to redirect
                    if (confirm('Đăng ký thành công! Bạn có muốn quay lại trang chủ?')) {
                        window.location.href = '/';
                    }
                    hideProcessPopup();
                }, 2000);
            } else {
                // Update popup for error
                updateProcessPopup(
                    "Đăng ký không thành công", 
                    `Đã xảy ra lỗi: ${data.message}`,
                    100
                );
                
                setTimeout(hideProcessPopup, 2000);
                captureStatus.textContent = `Lỗi: ${data.message}`;
                submitRegistrationBtn.disabled = false;
            }
        } catch (err) {
            // Update popup for connection error
            updateProcessPopup(
                "Lỗi kết nối", 
                "Không thể kết nối với máy chủ. Vui lòng kiểm tra kết nối mạng và thử lại.",
                100
            );
            
            setTimeout(hideProcessPopup, 2000);
            console.error('Lỗi khi đăng ký:', err);
            captureStatus.textContent = 'Lỗi kết nối. Vui lòng thử lại.';
            submitRegistrationBtn.disabled = false;
        }
    }
    
    // Clean up resources when leaving the page
    window.addEventListener('beforeunload', () => {
        if (stream) {
            stream.getTracks().forEach(track => track.stop());
        }
    });
});
