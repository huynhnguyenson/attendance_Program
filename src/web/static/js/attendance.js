document.addEventListener('DOMContentLoaded', function() {
    // Elements
    const cameraFeed = document.getElementById('camera-feed');
    const cameraCanvas = document.getElementById('camera-canvas');
    const startCameraBtn = document.getElementById('start-camera');
    const startAttendanceBtn = document.getElementById('start-attendance');
    const attendanceStatus = document.getElementById('attendance-status');
    const progressBar = document.querySelector('.progress-value');
    const recognitionOverlay = document.getElementById('recognition-overlay');
    const attendanceResult = document.getElementById('attendance-result');
    const employeeNameDisplay = document.getElementById('employee-name');
    const attendanceTimeDisplay = document.getElementById('attendance-time');
    
    // Add recognition method selector
    const methodSelectorContainer = document.createElement('div');
    methodSelectorContainer.className = 'method-selector';
    methodSelectorContainer.innerHTML = `
        <label for="recognition-method">Phương pháp nhận diện:</label>
        <select id="recognition-method" class="select-method">
            <option value="sface">SFace (Mặc định)</option>
            <option value="knn">KNN (Machine Learning)</option>
            <option value="svm">SVM (Machine Learning)</option>
            <option value="ensemble">Ensemble (KNN + SVM)</option>
        </select>
    `;
    
    // Insert method selector after camera controls
    const cameraControls = document.querySelector('.camera-controls');
    cameraControls.insertAdjacentElement('afterend', methodSelectorContainer);
    
    // Add CSS for method selector
    const style = document.createElement('style');
    style.textContent = `
        .method-selector {
            margin: 15px 0;
            text-align: center;
        }
        .method-selector label {
            display: block;
            margin-bottom: 5px;
            font-weight: bold;
        }
        .select-method {
            padding: 8px 15px;
            border-radius: 4px;
            border: 1px solid #ddd;
            background-color: #f8f8f8;
            font-size: 14px;
            width: 100%;
            max-width: 300px;
        }
    `;
    document.head.appendChild(style);
    
    let stream = null;
    let capturing = false;
    let capturedImages = [];
    let captureCount = 0;
    let recognizing = false;
    const totalCaptures = 30;
    const captureInterval = 300; // ms
    
    // Initialize state
    updateProgress(0);
    
    // Event Listeners
    startCameraBtn.addEventListener('click', initCamera);
    startAttendanceBtn.addEventListener('click', startAttendanceCapture);
    
    // Real-time face recognition variables
    let lastRecognitionTime = 0;
    const recognitionCooldown = 1000; // ms between recognition attempts
    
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
            startAttendanceBtn.disabled = false;
            
            attendanceStatus.textContent = 'Camera đã sẵn sàng. Nhìn thẳng vào camera và nhấn "Điểm Danh"';
            
            // Start periodic frame grabbing for real-time recognition
            startRealTimeRecognition();
            
        } catch (err) {
            console.error('Lỗi khi truy cập camera:', err);
            attendanceStatus.textContent = 'Không thể truy cập camera. Vui lòng kiểm tra quyền truy cập.';
        }
    }
    
    // Real-time face recognition
    function startRealTimeRecognition() {
        if (!stream) return;
        
        const context = cameraCanvas.getContext('2d');
        cameraCanvas.width = cameraFeed.videoWidth;
        cameraCanvas.height = cameraFeed.videoHeight;
        
        // Function to process a video frame
        function processFrame() {
            if (!stream) return;
            
            // Only process every second to avoid overwhelming the system
            const now = Date.now();
            if (now - lastRecognitionTime > recognitionCooldown && !capturing && !recognizing) {
                lastRecognitionTime = now;
                recognizing = true;
                
                // Draw the current frame
                context.drawImage(cameraFeed, 0, 0, cameraCanvas.width, cameraCanvas.height);
                
                // We would send this frame to our backend for recognition in a real system
                // For this demo, we'll simulate recognition with random names
                
                // In a real implementation, this is where you'd call an API endpoint
                // that performs server-side face recognition
                
                // For demo purposes only - simulate recognition
                simulateRealTimeRecognition();
            }
            
            // Continue the loop
            requestAnimationFrame(processFrame);
        }
        
        // Start processing
        processFrame();
    }
    
    // Simulate real-time recognition
    function simulateRealTimeRecognition() {
        // In a real implementation, you would actually send the frame to the backend
        // Here we just display a simulation message
        
        // 30% chance of "recognizing" someone
        if (Math.random() < 0.3) {
            recognitionOverlay.textContent = "Đang nhận diện...";
            recognitionOverlay.style.color = "yellow";
            
            setTimeout(() => {
                recognitionOverlay.textContent = "";
                recognizing = false;
            }, 1000);
        } else {
            recognizing = false;
        }
    }
    
    // Process popup elements
    const processPopup = document.getElementById('processPopup');
    const processTitle = document.getElementById('processTitle');
    const processMessage = document.getElementById('processMessage');
    const processProgress = document.getElementById('processProgress');
    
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
    
    // Start attendance capture process
    function startAttendanceCapture() {
        if (!stream) return;
        
        // Reset state
        capturedImages = [];
        captureCount = 0;
        updateProgress(0);
        attendanceResult.style.display = 'none';
        
        capturing = true;
        startAttendanceBtn.disabled = true;
        
        // Get selected recognition method
        const recognitionMethod = document.getElementById('recognition-method').value;
        
        // Show friendly capture popup with changed text
        showProcessPopup(
            `Đang chấm công (${recognitionMethod.toUpperCase()})`, 
            "Hệ thống đang chụp ảnh để xác minh danh tính của bạn. Vui lòng giữ nguyên và nhìn thẳng vào camera.",
            0
        );
        
        // Start capture loop
        captureLoop();
    }
    
    // Capture loop
    function captureLoop() {
        if (!capturing || captureCount >= totalCaptures) {
            finishCapturing();
            return;
        }
        
        captureImage();
        captureCount++;
        const progress = (captureCount / totalCaptures) * 100;
        updateProgress(progress);
        
        // Update process popup with loading percentage
        updateProcessPopup(
            `Đang chấm công (${document.getElementById('recognition-method').value.toUpperCase()})`, 
            `Đang quét khuôn mặt... ${Math.round(progress)}%`,
            progress
        );
        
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
        
        attendanceStatus.textContent = `Đã chụp ${captureCount}/${totalCaptures} ảnh...`;
    }
    
    // Finish capturing
    function finishCapturing() {
        capturing = false;
        
        // Update process popup
        updateProcessPopup(
            `Đang chấm công (${document.getElementById('recognition-method').value.toUpperCase()})`, 
            "Đang xử lý dữ liệu khuôn mặt... 100%",
            100
        );
        
        attendanceStatus.textContent = 'Đang xử lý nhận diện...';
        processAttendance();
    }
    
    // Update progress bar
    function updateProgress(percent) {
        progressBar.style.width = `${percent}%`;
    }
    
    // Process attendance
    async function processAttendance() {
        if (capturedImages.length === 0) {
            attendanceStatus.textContent = 'Không có ảnh để xử lý. Vui lòng thử lại.';
            startAttendanceBtn.disabled = false;
            return;
        }
        
        try {
            const recognitionMethod = document.getElementById('recognition-method').value;
            
            updateProcessPopup(
                `Đang chấm công (${recognitionMethod.toUpperCase()})`, 
                "Đang gửi dữ liệu đến máy chủ...",
                100
            );
            
            const response = await fetch('/api/take-attendance', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({
                    images: capturedImages,
                    method: recognitionMethod
                })
            });
            
            const data = await response.json();
            
            if (data.success) {
                // Update popup for success
                updateProcessPopup(
                    "Chấm công thành công!", 
                    `Xin chào ${data.employee.name}! Hệ thống đã ghi nhận sự có mặt của bạn vào lúc ${data.employee.timestamp}.`,
                    100
                );
                
                // Display attendance details
                attendanceStatus.textContent = data.message;
                
                // Display attendance details
                employeeNameDisplay.textContent = data.employee.name;
                attendanceTimeDisplay.textContent = data.employee.timestamp;
                
                // Add method info to attendance result if it doesn't exist
                let methodInfo = document.getElementById('recognition-method-info');
                if (!methodInfo) {
                    methodInfo = document.createElement('p');
                    methodInfo.id = 'recognition-method-info';
                    document.querySelector('.result-content').appendChild(methodInfo);
                }
                methodInfo.innerHTML = `<strong>Phương pháp nhận diện:</strong> ${data.employee.method || recognitionMethod.toUpperCase()}`;
                
                attendanceResult.style.display = 'block';
                
                // Hide popup after delay
                setTimeout(hideProcessPopup, 3000);
                
                // Enable button after a delay
                setTimeout(() => {
                    startAttendanceBtn.disabled = false;
                }, 3000);
            } else {
                // Update popup for error
                updateProcessPopup(
                    "Chấm công không thành công", 
                    `Không thể nhận diện khuôn mặt. Có thể bạn chưa đăng ký hoặc điều kiện ánh sáng không tốt. Vui lòng thử lại.`,
                    100
                );
                
                setTimeout(hideProcessPopup, 3000);
                attendanceStatus.textContent = `Lỗi: ${data.message}`;
                startAttendanceBtn.disabled = false;
            }
        } catch (err) {
            // Update popup for connection error
            updateProcessPopup(
                "Lỗi kết nối", 
                "Không thể kết nối với máy chủ. Vui lòng kiểm tra kết nối mạng và thử lại.",
                100
            );
            
            setTimeout(hideProcessPopup, 3000);
            console.error('Lỗi khi xử lý điểm danh:', err);
            attendanceStatus.textContent = 'Lỗi kết nối. Vui lòng thử lại.';
            startAttendanceBtn.disabled = false;
        }
    }
    
    // Clean up resources when leaving the page
    window.addEventListener('beforeunload', () => {
        if (stream) {
            stream.getTracks().forEach(track => track.stop());
        }
    });
});
