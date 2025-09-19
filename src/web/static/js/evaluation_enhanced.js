// Enhanced Evaluation Functionality

// DOM Elements
let evaluateButton;
let modelTabs;
let tabContents;
let modelReports = {};
let isLoading = false;

// Initialization
document.addEventListener('DOMContentLoaded', function() {
    initializeElements();
    setupEventListeners();
    loadInitialData();
});

// Initialize DOM Elements
function initializeElements() {
    evaluateButton = document.getElementById('evaluate-all-btn');
    modelTabs = document.querySelectorAll('.tab');
    tabContents = document.querySelectorAll('.tab-content');
}

// Setup Event Listeners
function setupEventListeners() {
    if (evaluateButton) {
        evaluateButton.addEventListener('click', evaluateAllModels);
    }
    
    // Tab switching
    if (modelTabs) {
        modelTabs.forEach(tab => {
            tab.addEventListener('click', function() {
                const tabId = this.getAttribute('data-tab');
                switchTab(tabId);
                
                // Load report data if not already loaded
                if (tabId !== 'overview') {
                    loadModelReport(tabId);
                }
            });
        });
    }
}

// Load Initial Data
function loadInitialData() {
    // Load initial accuracy data for models
    ['knn', 'svm', 'ensemble'].forEach(modelType => {
        fetch(`/api/get-evaluation-report/${modelType}`)
            .then(response => {
                if (!response.ok) {
                    return null;
                }
                return response.text();
            })
            .then(data => {
                if (data) {
                    modelReports[modelType] = data;
                    const accuracyMatch = data.match(/Accuracy:\s*([\d.]+)%/);
                    if (accuracyMatch && accuracyMatch[1]) {
                        const accuracy = parseFloat(accuracyMatch[1]);
                        updateAccuracyUI(modelType, accuracy);
                    }
                }
            })
            .catch(error => {
                console.error(`Lỗi khi lấy báo cáo ${modelType}:`, error);
            });
    });
}

// Switch Tab
function switchTab(tabId) {
    // Hide all content
    tabContents.forEach(content => {
        content.classList.remove('active');
    });
    
    // Deselect all tabs
    modelTabs.forEach(tab => {
        tab.classList.remove('active');
    });
    
    // Show selected content
    const selectedContent = document.getElementById(`${tabId}-content`);
    if (selectedContent) {
        selectedContent.classList.add('active');
    }
    
    // Select corresponding tab
    const selectedTab = document.querySelector(`.tab[data-tab="${tabId}"]`);
    if (selectedTab) {
        selectedTab.classList.add('active');
    }
    
    // Load report if this is a model tab
    if (tabId !== 'overview') {
        loadModelReport(tabId);
    }
}

// Load Model Report
function loadModelReport(modelType) {
    // Check if we already have the report
    if (modelReports[modelType]) {
        displayModelReport(modelType, modelReports[modelType]);
        return;
    }
    
    // Show loading
    showLoading(modelType, true);
    
    // Fetch the report
    fetch(`/api/get-evaluation-report/${modelType}`)
        .then(response => {
            if (!response.ok) {
                throw new Error('Network response was not ok');
            }
            return response.text();
        })
        .then(data => {
            // Save and display the report
            modelReports[modelType] = data;
            displayModelReport(modelType, data);
            showLoading(modelType, false);
            
            // Update accuracy in overview
            const accuracyMatch = data.match(/Accuracy:\s*([\d.]+)%/);
            if (accuracyMatch && accuracyMatch[1]) {
                const accuracy = parseFloat(accuracyMatch[1]);
                updateAccuracyUI(modelType, accuracy);
            }
        })
        .catch(error => {
            console.error(`Error loading ${modelType} report:`, error);
            showLoading(modelType, false);
            
            const reportContent = document.getElementById(`${modelType}-report-content`);
            if (reportContent) {
                reportContent.innerHTML = `<div class="alert alert-danger">Lỗi khi lấy báo cáo: ${error.message}</div>`;
            }
        });
}

// Display Model Report
function displayModelReport(modelType, reportText) {
    const reportContent = document.getElementById(`${modelType}-report-content`);
    if (reportContent) {
        reportContent.innerHTML = reportText.replace(/\n/g, '<br>');
    }
}

// Evaluate All Models
function evaluateAllModels() {
    if (isLoading) return;
    isLoading = true;
    
    // Update UI to show evaluation is in progress
    updateEvaluationStatus('evaluating');
    
    // Call the API to evaluate all models
    fetch('/api/evaluate-models')
        .then(response => {
            if (!response.ok) {
                throw new Error('Network response was not ok');
            }
            return response.json();
        })
        .then(data => {
            isLoading = false;
            
            if (data.success) {
                // Update UI with results
                updateEvaluationStatus('complete');
                
                // Update model accuracy displays
                for (const [modelType, result] of Object.entries(data.results)) {
                    updateAccuracyUI(modelType, result.accuracy * 100);
                    
                    // Clear cached reports so they'll be reloaded with new data
                    modelReports[modelType] = null;
                }
                
                // Reload reports for current tab
                const activeTab = document.querySelector('.tab.active');
                if (activeTab) {
                    const tabId = activeTab.getAttribute('data-tab');
                    if (tabId !== 'overview') {
                        loadModelReport(tabId);
                    }
                }
                
                // Refresh chart images (add timestamp to prevent caching)
                refreshChartImages();
                
                showNotification('Đánh giá mô hình thành công!', 'success');
            } else {
                updateEvaluationStatus('error');
                showNotification(`Lỗi: ${data.message}`, 'error');
            }
        })
        .catch(error => {
            isLoading = false;
            updateEvaluationStatus('error');
            showNotification(`Lỗi đánh giá mô hình: ${error.message}`, 'error');
        });
}

// Update Evaluation Status
function updateEvaluationStatus(status) {
    const evaluateButton = document.getElementById('evaluate-all-btn');
    
    if (!evaluateButton) return;
    
    // Reset button state
    evaluateButton.disabled = (status === 'evaluating');
    
    // Update button text based on status
    switch(status) {
        case 'evaluating':
            evaluateButton.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Đang đánh giá...';
            // Update badges
            ['knn', 'svm', 'ensemble'].forEach(model => {
                const badge = document.getElementById(`${model}-badge`);
                if (badge) {
                    badge.textContent = 'Đang đánh giá...';
                    badge.className = 'model-badge';
                }
            });
            break;
        case 'complete':
            evaluateButton.innerHTML = '<i class="fas fa-check"></i> Đánh giá hoàn tất';
            setTimeout(() => {
                evaluateButton.innerHTML = '<i class="fas fa-sync-alt"></i> Đánh giá tất cả';
            }, 3000);
            break;
        case 'error':
            evaluateButton.innerHTML = '<i class="fas fa-exclamation-triangle"></i> Thử lại';
            break;
        default:
            evaluateButton.innerHTML = '<i class="fas fa-sync-alt"></i> Đánh giá tất cả';
    }
}

// Update Accuracy UI
function updateAccuracyUI(modelType, accuracy) {
    // Update accuracy bar
    const accuracyBar = document.getElementById(`${modelType}-accuracy-bar`);
    if (accuracyBar) {
        accuracyBar.style.width = `${accuracy}%`;
    }
    
    // Update accuracy value
    const accuracyValue = document.getElementById(`${modelType}-accuracy-value`);
    if (accuracyValue) {
        accuracyValue.textContent = `${accuracy.toFixed(2)}%`;
    }
    
    // Update badge
    const badge = document.getElementById(`${modelType}-badge`);
    if (badge) {
        badge.textContent = `Độ chính xác: ${accuracy.toFixed(2)}%`;
        badge.className = 'model-badge';
        
        if (accuracy >= 90) {
            badge.classList.add('good');
        } else if (accuracy >= 70) {
            badge.classList.add('medium');
        } else {
            badge.classList.add('bad');
        }
    }
}

// Refresh Chart Images
function refreshChartImages() {
    const timestamp = new Date().getTime();
    
    // Update comparison chart
    const comparisonChart = document.getElementById('comparison-chart');
    if (comparisonChart) {
        const src = comparisonChart.src.split('?')[0];
        comparisonChart.src = `${src}?t=${timestamp}`;
    }
    
    // Update all other chart images
    document.querySelectorAll('.chart-image').forEach(img => {
        if (img.id !== 'comparison-chart') {
            const src = img.src.split('?')[0];
            img.src = `${src}?t=${timestamp}`;
        }
    });
}

// Show/Hide Loading
function showLoading(modelType, show) {
    const loadingElement = document.getElementById(`loading-${modelType}`);
    if (!loadingElement) return;
    
    if (show) {
        loadingElement.style.display = 'flex';
    } else {
        loadingElement.style.display = 'none';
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
        container.className = 'notification-container';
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
            
            // Remove container if empty
            if (notificationContainer && notificationContainer.children.length === 0) {
                notificationContainer.parentNode.removeChild(notificationContainer);
            }
        }, 500);
    }, 5000);
}