// Enhanced Register Functionality

// DOM Elements
let videoElement;
let captureButton;
let startCameraButton;
let nameInput;
let photoGallery;
let submitButton;
let resetButton;
let progressBar;
let progressText;
let maxPhotos = 30;
let capturedPhotos = [];
let isStreamActive = false;
let stream = null;
let detectionInterval = null;
let isCapturing = false;
let currentPosition = 0;

// Positions for face registration
const positions = [
    { name: 'center', text: 'Nhìn thẳng vào camera', count: 6 },
    { name: 'left', text: 'Nghiêng nhẹ đầu sang trái', count: 6 },
    { name: 'right', text: 'Nghiêng nhẹ đầu sang phải', count: 6 },
    { name: 'up', text: 'Ngẩng đầu lên trên', count: 6 },
    { name: 'down', text: 'Cúi đầu xuống dưới', count: 6 }
];

// Initialization
document.addEventListener('DOMContentLoaded', function() {
    initializeElements();
    setupEventListeners();
});

// Initialize DOM Elements
function initializeElements() {
    videoElement = document.getElementById('camera-feed');
    startCameraButton = document.getElementById('start-camera');
    captureButton = document.getElementById('start-capture');
    nameInput = document.getElementById('employee-name');
    photoGallery = document.getElementById('image-previews');
    submitButton = document.getElementById('submit-registration');
    resetButton = document.getElementById('retake-photos');
    progressBar = document.querySelector('.progress-value');
    progressText = document.querySelector('.progress-text');
}

// Setup Event Listeners
function setupEventListeners() {
    if (startCameraButton) {
        startCameraButton.addEventListener('click', initializeCamera);
    }
    
    if (captureButton) {
        captureButton.addEventListener('click', startCapturing);
    }
    
    if (submitButton) {
        submitButton.addEventListener('click', submitRegistration);
    }
    
    if (resetButton) {
        resetButton.addEventListener('click', resetForm);
    }
    
    if (nameInput) {
        nameInput.addEventListener('input', validateForm);
    }
}

// Initialize Camera
function initializeCamera() {
    if (!videoElement) return;
    
    if (isStreamActive && stream) {
        stopStream();
    }
    
    // Update camera status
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
            
            // Hide start camera button if it exists
            if (startCameraButton) {
                startCameraButton.style.display = 'none';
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
    if (startCameraButton) {
        startCameraButton.style.display = 'inline-flex';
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
function updateProgress(percent = 0, message = 'Chưa bắt đầu') {
    if (progressBar) {
        progressBar.style.width = `${percent}%`;
    }
    
    if (progressText) {
        progressText.textContent = message;
    }
}

// Start capturing images
function startCapturing() {
    if (!isStreamActive || isCapturing) return;
    
    // Check if employee name is provided
    if (!nameInput.value.trim()) {
        showNotification('Vui lòng nhập tên nhân viên trước khi chụp ảnh.', 'warning');
        return;
    }
    
    // Reset state
    capturedPhotos = [];
    photoGallery.innerHTML = '';
    isCapturing = true;
    currentPosition = 0;
    
    // Update UI
    captureButton.disabled = true;
    updateProgress(0, 'Bắt đầu chụp ảnh...');
    
    // Show process popup with instructions
    showProcessPopup(true, 'Chuẩn bị chụp ảnh', 'Hệ thống sẽ chụp nhiều ảnh ở các góc khác nhau. Vui lòng làm theo hướng dẫn.', 10);
    
    // Show notification
    showNotification('Bắt đầu quá trình chụp ảnh. Hãy làm theo hướng dẫn trên màn hình.', 'info');
    
    // Start capture process after a short delay
    setTimeout(() => {
        // Hide process popup
        showProcessPopup(false);
        
        // Update position indicator
        updatePositionIndicator();
        
        // Start capture process
        captureNextPosition();
    }, 2000);
}

// Update position indicator
function updatePositionIndicator() {
    const positionIndicator = document.getElementById('position-indicator');
    const positionCount = document.getElementById('position-count');
    
    if (!positionIndicator || !positionCount) return;
    
    const position = positions[currentPosition];
    positionIndicator.textContent = position.text;
    
    // Show arrows based on position
    const arrowLeft = document.getElementById('direction-arrow-left');
    const arrowRight = document.getElementById('direction-arrow-right');
    const arrowUp = document.getElementById('direction-arrow-up');
    const arrowDown = document.getElementById('direction-arrow-down');
    
    if (arrowLeft) arrowLeft.style.display = position.name === 'left' ? 'block' : 'none';
    if (arrowRight) arrowRight.style.display = position.name === 'right' ? 'block' : 'none';
    if (arrowUp) arrowUp.style.display = position.name === 'up' ? 'block' : 'none';
    if (arrowDown) arrowDown.style.display = position.name === 'down' ? 'block' : 'none';
}

// Capture photos for the current position
function captureNextPosition() {
    if (currentPosition >= positions.length) {
        // All positions captured
        finishCapturing();
        return;
    }
    
    const position = positions[currentPosition];
    let capturedForPosition = 0;
    
    // Display position guidance
    const positionCount = document.getElementById('position-count');
    if (positionCount) {
        positionCount.textContent = `0/${position.count}`;
    }
    
    // Update progress
    const totalProgress = (currentPosition / positions.length) * 100;
    updateProgress(totalProgress, `Vị trí ${currentPosition + 1}/${positions.length}: ${position.text}`);
    
    // Show position instruction
    showNotification(`Vị trí ${currentPosition + 1}: ${position.text}`, 'info');
    
    // Show position instruction popup
    const positionTitle = `Vị trí ${currentPosition + 1}/${positions.length}`;
    const positionMessage = `${position.text}. Hệ thống sẽ tự động chụp ${position.count} ảnh, vui lòng giữ nguyên tư thế.`;
    showProcessPopup(true, positionTitle, positionMessage, 20);
    
    // Pause briefly to allow user to adjust position
    setTimeout(() => {
        // Hide the popup before capturing
        showProcessPopup(false);
        
        // Start capturing for this position after a short delay
        setTimeout(() => {
            showNotification(`Đang chụp vị trí ${currentPosition + 1}: ${position.text}`, 'info');
            
            // Start capturing for this position
            const capturePositionInterval = setInterval(() => {
                if (capturedForPosition >= position.count) {
                    // Move to next position
                    clearInterval(capturePositionInterval);
                    
                    // Show completion for this position
                    const completionMessage = `Hoàn thành vị trí ${currentPosition + 1}/${positions.length}`;
                    showNotification(completionMessage, 'success');
                    
                    if (currentPosition < positions.length - 1) {
                        // Show preparation for next position
                        const nextPosition = positions[currentPosition + 1];
                        const nextPositionMessage = `Chuẩn bị cho vị trí tiếp theo: ${nextPosition.text}`;
                        showProcessPopup(true, 'Chuyển vị trí', nextPositionMessage, 50);
                        
                        // Move to next position after a delay
                        setTimeout(() => {
                            showProcessPopup(false);
                            currentPosition++;
                            setTimeout(captureNextPosition, 500);
                        }, 2000);
                    } else {
                        // This was the last position
                        currentPosition++;
                        setTimeout(captureNextPosition, 500);
                    }
                    return;
                }
                
                // Capture photo
                capturePhoto();
                capturedForPosition++;
                
                // Update position count
                if (positionCount) {
                    positionCount.textContent = `${capturedForPosition}/${position.count}`;
                }
                
                // Update overall progress
                const captureProgress = (currentPosition / positions.length) * 100 + 
                                      (capturedForPosition / position.count) * (100 / positions.length);
                updateProgress(captureProgress, `Vị trí ${currentPosition + 1}: ${capturedForPosition}/${position.count} ảnh`);
                
            }, 500); // Capture a photo every 500ms
        }, 1000);
    }, 3000);
}

// Capture a single photo
function capturePhoto() {
    if (!isStreamActive || capturedPhotos.length >= maxPhotos) return;
    
    // Capture image from video
    const canvas = document.createElement('canvas');
    canvas.width = videoElement.videoWidth;
    canvas.height = videoElement.videoHeight;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(videoElement, 0, 0, canvas.width, canvas.height);
    
    // Get image as base64
    const imageData = canvas.toDataURL('image/jpeg');
    capturedPhotos.push(imageData);
    
    // Visual feedback for capture
    const flashElement = document.createElement('div');
    flashElement.className = 'camera-flash';
    document.body.appendChild(flashElement);
    
    // Play camera shutter sound if available
    try {
        const shutterSound = new Audio('/static/sounds/camera-shutter.mp3');
        shutterSound.play().catch(e => console.log('Could not play shutter sound', e));
    } catch (e) {
        // Sound playback not supported or sound file not found
        console.log('Could not create audio element', e);
    }
    
    // Remove flash after animation
    setTimeout(() => {
        document.body.removeChild(flashElement);
    }, 300);
    
    // Add image to preview with animation
    addImageToPreview(imageData);
    
    // Update capture count on screen
    const totalCaptured = capturedPhotos.length;
    const currentPosName = positions[currentPosition].name;
    const currentPosCount = positions[currentPosition].count;
    const posInCurrentGroup = totalCaptured % currentPosCount || currentPosCount;
    
    // Update progress more precisely
    const totalProgress = ((currentPosition / positions.length) * 100) + 
                         ((posInCurrentGroup / positions[currentPosition].count) * (100 / positions.length));
    
    updateProgress(totalProgress, `Đã chụp ${totalCaptured}/${maxPhotos} ảnh (Vị trí: ${posInCurrentGroup}/${currentPosCount})`);
}

// Add image to preview
function addImageToPreview(imageData) {
    if (!photoGallery) return;
    
    const imgContainer = document.createElement('div');
    imgContainer.className = 'photo-item animate__animated animate__zoomIn';
    
    const img = document.createElement('img');
    img.src = imageData;
    img.alt = `Captured Image ${capturedPhotos.length}`;
    
    // Add a nice label showing the position and photo number
    const posName = positions[currentPosition].name;
    const posIndex = capturedPhotos.length % positions[currentPosition].count || positions[currentPosition].count;
    const label = document.createElement('div');
    label.className = 'photo-label';
    label.textContent = `${posName.charAt(0).toUpperCase() + posName.slice(1)} #${posIndex}`;
    
    imgContainer.appendChild(img);
    imgContainer.appendChild(label);
    photoGallery.appendChild(imgContainer);
    
    // Scroll to the newly added image
    photoGallery.scrollTop = photoGallery.scrollHeight;
}

// Finish capturing process
function finishCapturing() {
    isCapturing = false;
    
    // Show completion popup
    showProcessPopup(true, 'Hoàn thành chụp ảnh', 
                   `Đã chụp đủ ${capturedPhotos.length} ảnh cho tất cả vị trí. Vui lòng kiểm tra và tiếp tục.`, 100);
    
    // Update UI
    updateProgress(100, `Đã chụp ${capturedPhotos.length} ảnh`);
    captureButton.disabled = true;
    submitButton.disabled = false;
    resetButton.disabled = false;
    
    // Show notification
    showNotification('Chụp ảnh hoàn tất! Vui lòng kiểm tra và nhấn "Đăng Ký" để tiếp tục.', 'success');
    
    // Hide position guidance
    const positionIndicator = document.getElementById('position-indicator');
    const positionCount = document.getElementById('position-count');
    if (positionIndicator) positionIndicator.textContent = 'Chụp ảnh hoàn tất';
    if (positionCount) positionCount.textContent = '';
    
    // Hide direction arrows
    const arrows = ['left', 'right', 'up', 'down'];
    arrows.forEach(direction => {
        const arrow = document.getElementById(`direction-arrow-${direction}`);
        if (arrow) arrow.style.display = 'none';
    });
    
    // Hide the process popup after a delay
    setTimeout(() => {
        showProcessPopup(false);
    }, 3000);
}

// Update Photo Gallery
function updatePhotoGallery() {
    if (!photoGallery) return;
    
    photoGallery.innerHTML = '';
    
    capturedPhotos.forEach((photo, index) => {
        const photoElement = document.createElement('div');
        photoElement.className = 'photo-item';
        
        photoElement.innerHTML = `
            <img src="${photo}" alt="Ảnh ${index + 1}">
            <div class="photo-actions">
                <button class="btn-remove" data-index="${index}" title="Xóa ảnh">
                    <i class="fas fa-trash-alt"></i>
                </button>
            </div>
        `;
        
        photoGallery.appendChild(photoElement);
        
        // Add event listener to remove button
        const removeButton = photoElement.querySelector('.btn-remove');
        if (removeButton) {
            removeButton.addEventListener('click', function() {
                const index = parseInt(this.getAttribute('data-index'));
                removePhoto(index);
            });
        }
    });
}

// Remove Photo
function removePhoto(index) {
    if (index < 0 || index >= capturedPhotos.length) return;
    
    capturedPhotos.splice(index, 1);
    updatePhotoGallery();
    updateProgress();
    validateForm();
    
    // Enable capture button again if needed
    if (captureButton && capturedPhotos.length < maxPhotos) {
        captureButton.disabled = false;
    }
}

// Update Progress
function updateProgress() {
    if (!progressBar || !progressText) return;
    
    const progress = (capturedPhotos.length / maxPhotos) * 100;
    progressBar.style.width = `${progress}%`;
    progressText.textContent = `${capturedPhotos.length}/${maxPhotos} ảnh`;
}

// Validate Form
function validateForm() {
    if (!submitButton) return;
    
    const name = nameInput ? nameInput.value.trim() : '';
    const hasPhotos = capturedPhotos.length > 0;
    
    submitButton.disabled = !(name && hasPhotos);
}

// Submit Registration
function submitRegistration() {
    const name = nameInput ? nameInput.value.trim() : '';
    
    if (!name || capturedPhotos.length === 0) {
        showNotification('Vui lòng nhập tên và chụp ít nhất 1 ảnh', 'warning');
        return;
    }
    
    // Show processing popup
    showProcessPopup(true, 'Đang xử lý đăng ký', 'Đang lưu thông tin và xử lý hình ảnh khuôn mặt...', 10);
    
    // Disable submit button
    if (submitButton) {
        submitButton.disabled = true;
        submitButton.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Đang xử lý...';
    }
    
    // Get checkbox value
    const trainMLCheckbox = document.getElementById('train-ml');
    const trainML = trainMLCheckbox ? trainMLCheckbox.checked : false;
    
    // Send to API
    fetch('/api/register', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json'
        },
        body: JSON.stringify({
            name: name,
            images: capturedPhotos,
            train_ml: trainML
        })
    })
    .then(response => response.json())
    .then(data => {
        // Update process popup
        showProcessPopup(false);
        
        if (data.success) {
            showNotification(data.message, 'success');
            showRegistrationSuccess(name);
        } else {
            showNotification(data.message, 'error');
            // Re-enable submit button
            if (submitButton) {
                submitButton.disabled = false;
                submitButton.innerHTML = '<i class="fas fa-save"></i> Đăng Ký';
            }
        }
    })
    .catch(error => {
        console.error('Error:', error);
        showProcessPopup(false);
        showNotification('Lỗi khi đăng ký. Vui lòng thử lại.', 'error');
        
        // Re-enable submit button
        if (submitButton) {
            submitButton.disabled = false;
            submitButton.innerHTML = '<i class="fas fa-save"></i> Đăng Ký';
        }
    });
}

// Show Registration Success
function showRegistrationSuccess(name) {
    // Stop the camera
    stopStream();
    
    // Clear the form
    resetForm(false);
    
    // Show success card
    const mainContent = document.querySelector('main');
    if (mainContent) {
        const successCard = document.createElement('div');
        successCard.className = 'success-card animate__animated animate__fadeIn';
        
        successCard.innerHTML = `
            <div class="success-icon">
                <i class="fas fa-check-circle"></i>
            </div>
            <h2>Đăng ký thành công!</h2>
            <p>Nhân viên <strong>${name}</strong> đã được thêm vào hệ thống.</p>
            <div class="success-actions">
                <button id="new-registration" class="btn primary">
                    <i class="fas fa-user-plus"></i> Đăng ký nhân viên mới
                </button>
                <a href="/" class="btn outline">
                    <i class="fas fa-home"></i> Về trang chủ
                </a>
            </div>
        `;
        
        mainContent.appendChild(successCard);
        
        // Hide the registration form
        const registrationForm = document.querySelector('.registration-form');
        if (registrationForm) {
            registrationForm.style.display = 'none';
        }
        
        // Add event listener to new registration button
        const newRegistrationButton = document.getElementById('new-registration');
        if (newRegistrationButton) {
            newRegistrationButton.addEventListener('click', function() {
                // Remove success card
                mainContent.removeChild(successCard);
                
                // Show registration form
                if (registrationForm) {
                    registrationForm.style.display = 'block';
                }
                
                // Initialize camera
                initializeCamera();
            });
        }
    }
}

// Reset Form
function resetForm(reinitCamera = true) {
    // Clear input
    if (nameInput) {
        nameInput.value = '';
    }
    
    // Clear photos
    capturedPhotos = [];
    updatePhotoGallery();
    updateProgress();
    
    // Reset buttons
    if (submitButton) {
        submitButton.disabled = true;
    }
    
    if (captureButton) {
        captureButton.disabled = false;
    }
    
    // Reinitialize camera if needed
    if (reinitCamera) {
        initializeCamera();
    }
}

// Show/Hide Loading Indicator
function showLoading(show) {
    const loadingIndicator = document.getElementById('loading-indicator');
    if (!loadingIndicator) return;
    
    if (show) {
        loadingIndicator.style.display = 'flex';
    } else {
        loadingIndicator.style.display = 'none';
    }
}

// Show/Hide Process Popup
function showProcessPopup(show, title = 'Đang xử lý', message = 'Vui lòng đợi trong giây lát...', progress = 0) {
    const processPopup = document.getElementById('processPopup');
    const processTitle = document.getElementById('processTitle');
    const processMessage = document.getElementById('processMessage');
    const processProgress = document.getElementById('processProgress');
    
    if (!processPopup) return;
    
    if (show) {
        // Update popup content
        if (processTitle) processTitle.textContent = title;
        if (processMessage) processMessage.textContent = message;
        if (processProgress) processProgress.style.width = `${progress}%`;
        
        // Show popup
        processPopup.classList.add('show');
        
        // Auto progress animation
        if (processProgress) {
            let currentProgress = progress;
            const progressInterval = setInterval(() => {
                currentProgress += Math.random() * 5;
                if (currentProgress > 90) {
                    clearInterval(progressInterval);
                    currentProgress = 90;
                }
                processProgress.style.width = `${currentProgress}%`;
            }, 500);
            
            // Store interval ID to clear it later
            processPopup.dataset.intervalId = progressInterval;
        }
    } else {
        // Clear any intervals
        if (processPopup.dataset.intervalId) {
            clearInterval(parseInt(processPopup.dataset.intervalId));
            delete processPopup.dataset.intervalId;
        }
        
        // Complete progress animation before hiding
        if (processProgress) {
            processProgress.style.width = '100%';
            
            // Hide after animation completes
            setTimeout(() => {
                processPopup.classList.remove('show');
            }, 500);
        } else {
            processPopup.classList.remove('show');
        }
    }
}

// Show Notification
function showNotification(message, type = 'info') {
    const notification = document.createElement('div');
    notification.className = `notification ${type} animate__animated animate__fadeIn`;
    
    let icon;
    switch(type) {
        case 'success':
            icon = 'check-circle';
            break;
        case 'error':
            icon = 'exclamation-circle';
            break;
        case 'warning':
            icon = 'exclamation-triangle';
            break;
        default:
            icon = 'info-circle';
    }
    
    notification.innerHTML = `
        <div class="notification-icon">
            <i class="fas fa-${icon}"></i>
        </div>
        <div class="notification-message">${message}</div>
    `;
    
    // Add to DOM
    const notificationContainer = document.getElementById('notification-container');
    if (notificationContainer) {
        notificationContainer.appendChild(notification);
    } else {
        // Create container if it doesn't exist
        const container = document.createElement('div');
        container.id = 'notification-container';
        container.appendChild(notification);
        document.body.appendChild(container);
    }
    
    // Remove after timeout
    setTimeout(() => {
        notification.classList.remove('animate__fadeIn');
        notification.classList.add('animate__fadeOut');
        
        setTimeout(() => {
            if (notification.parentNode) {
                notification.parentNode.removeChild(notification);
            }
        }, 500);
    }, 5000);
}