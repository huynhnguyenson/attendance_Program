// Enhanced Index Page Functionality

// DOM Elements
let attendanceChartElement;
let attendanceChart;
let methodChartElement;
let methodChart;
let employeeList;

// Initialization
document.addEventListener('DOMContentLoaded', function() {
    initializeElements();
    loadDashboardData();
});

// Initialize DOM Elements
function initializeElements() {
    attendanceChartElement = document.getElementById('attendance-chart');
    methodChartElement = document.getElementById('method-chart');
    employeeList = document.getElementById('employee-list');
}

// Load Dashboard Data
function loadDashboardData() {
    // Load attendance statistics
    fetch('/api/attendance-stats')
        .then(response => response.json())
        .then(data => {
            if (data.success) {
                updateAttendanceStats(data);
                createAttendanceChart(data.daily_stats);
                createMethodChart(data.method_usage);
            }
        })
        .catch(error => {
            console.error('Error loading attendance stats:', error);
            showNotification('Lỗi khi tải dữ liệu thống kê điểm danh', 'error');
        });
    
    // Load employee preview
    fetch('/api/employees-preview')
        .then(response => response.json())
        .then(data => {
            if (data.success) {
                updateEmployeePreview(data);
            }
        })
        .catch(error => {
            console.error('Error loading employee preview:', error);
            showNotification('Lỗi khi tải danh sách nhân viên', 'error');
        });
}

// Update Attendance Statistics
function updateAttendanceStats(data) {
    const monthlyStats = data.monthly_stats;
    
    // Update summary cards
    updateStatCard('total-employees', monthlyStats.total_employees);
    updateStatCard('active-employees', monthlyStats.active_employees);
    updateStatCard('absent-employees', monthlyStats.absent_employees);
    updateStatCard('attendance-rate', `${monthlyStats.attendance_rate.toFixed(1)}%`);
}

// Update Stat Card
function updateStatCard(id, value) {
    const element = document.getElementById(id);
    if (element) {
        element.textContent = value;
    }
}

// Create Attendance Chart
function createAttendanceChart(dailyStats) {
    if (!attendanceChartElement) return;
    
    const ctx = attendanceChartElement.getContext('2d');
    
    if (attendanceChart) {
        attendanceChart.destroy();
    }
    
    attendanceChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: dailyStats.dates,
            datasets: [
                {
                    label: 'Vào làm',
                    data: dailyStats.check_ins,
                    backgroundColor: 'rgba(67, 97, 238, 0.7)',
                    borderColor: 'rgba(67, 97, 238, 1)',
                    borderWidth: 1
                },
                {
                    label: 'Tan làm',
                    data: dailyStats.check_outs,
                    backgroundColor: 'rgba(247, 37, 133, 0.7)',
                    borderColor: 'rgba(247, 37, 133, 1)',
                    borderWidth: 1
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                y: {
                    beginAtZero: true,
                    title: {
                        display: true,
                        text: 'Số lượt điểm danh'
                    }
                },
                x: {
                    title: {
                        display: true,
                        text: 'Ngày'
                    }
                }
            },
            plugins: {
                legend: {
                    position: 'top',
                },
                title: {
                    display: true,
                    text: 'Thống kê điểm danh 7 ngày gần đây'
                }
            }
        }
    });
}

// Create Method Usage Chart
function createMethodChart(methodUsage) {
    if (!methodChartElement) return;
    
    const ctx = methodChartElement.getContext('2d');
    
    if (methodChart) {
        methodChart.destroy();
    }
    
    const labels = Object.keys(methodUsage).map(key => {
        switch(key) {
            case 'sface': return 'SFace';
            case 'knn': return 'KNN';
            case 'svm': return 'SVM';
            case 'ensemble': return 'Ensemble';
            default: return key.toUpperCase();
        }
    });
    
    const data = Object.values(methodUsage);
    
    methodChart = new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels: labels,
            datasets: [{
                data: data,
                backgroundColor: [
                    'rgba(67, 97, 238, 0.7)',
                    'rgba(247, 37, 133, 0.7)',
                    'rgba(6, 214, 160, 0.7)',
                    'rgba(255, 209, 102, 0.7)'
                ],
                borderColor: [
                    'rgba(67, 97, 238, 1)',
                    'rgba(247, 37, 133, 1)',
                    'rgba(6, 214, 160, 1)',
                    'rgba(255, 209, 102, 1)'
                ],
                borderWidth: 1
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    position: 'right',
                },
                title: {
                    display: true,
                    text: 'Tỷ lệ sử dụng các phương pháp nhận diện'
                }
            }
        }
    });
}

// Update Employee Preview
function updateEmployeePreview(data) {
    if (!employeeList) return;
    
    employeeList.innerHTML = '';
    
    if (data.preview.length === 0) {
        employeeList.innerHTML = '<div class="empty-state">Chưa có nhân viên nào</div>';
        return;
    }
    
    data.preview.forEach(employee => {
        const employeeCard = document.createElement('div');
        employeeCard.className = 'employee-card';
        
        // Use a placeholder image if employee photo doesn't exist
        const photoUrl = employee.photo_url || 'https://via.placeholder.com/150?text=No+Photo';
        
        employeeCard.innerHTML = `
            <div class="employee-photo" style="background-image: url('${photoUrl}')"></div>
            <div class="employee-info">
                <div class="employee-name">${employee.name}</div>
                <div class="employee-id">ID: ${employee.id}</div>
            </div>
        `;
        
        employeeList.appendChild(employeeCard);
    });
    
    // Add "view all" card if there are more employees
    if (data.total_employees > data.preview.length) {
        const viewAllCard = document.createElement('div');
        viewAllCard.className = 'employee-card view-all';
        
        viewAllCard.innerHTML = `
            <div class="view-all-content">
                <div class="view-all-icon">
                    <i class="fas fa-users"></i>
                </div>
                <div class="view-all-text">Xem tất cả ${data.total_employees} nhân viên</div>
            </div>
        `;
        
        employeeList.appendChild(viewAllCard);
        
        // Add click event
        viewAllCard.addEventListener('click', function() {
            // Navigate to employee management page (future feature)
            showNotification('Tính năng quản lý nhân viên sẽ được phát triển trong phiên bản tới', 'info');
        });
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