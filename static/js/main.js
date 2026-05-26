document.addEventListener('DOMContentLoaded', function() {
    
    // Initialize Plotly Charts if data is present
    if (typeof plotHistData !== 'undefined' && plotHistData) {
        Plotly.newPlot('plot_hist', plotHistData.data, plotHistData.layout, {responsive: true});
    }
    
    if (typeof plotSeasonalData !== 'undefined' && plotSeasonalData) {
        Plotly.newPlot('plot_seasonal', plotSeasonalData.data, plotSeasonalData.layout, {responsive: true});
    }
    
    if (typeof plotForecastData !== 'undefined' && plotForecastData) {
        Plotly.newPlot('plot_forecast', plotForecastData.data, plotForecastData.layout, {responsive: true});
    }

    if (typeof plotResidData !== 'undefined' && plotResidData) {
        Plotly.newPlot('plot_resid', plotResidData.data, plotResidData.layout, {responsive: true});
    }

    // Set minimum datetime for input to be the last date in dataset
    const datetimeInput = document.getElementById('targetDatetime');
    if (datetimeInput && typeof lastDate !== 'undefined') {
        // Format lastDate for datetime-local input (YYYY-MM-DDThh:mm)
        const d = new Date(lastDate);
        // Add 1 hour to minimum time
        d.setHours(d.getHours() + 1);
        const isoString = d.toISOString().slice(0, 16);
        datetimeInput.min = isoString;
        datetimeInput.value = isoString;
    }

    // Handle Prediction Form Submission
    const form = document.getElementById('predictionForm');
    const predictBtn = document.getElementById('predictBtn');
    const resultPanel = document.getElementById('resultPanel');
    const resCount = document.getElementById('resCount');
    const resStatus = document.getElementById('resStatus');

    if (form) {
        form.addEventListener('submit', async function(e) {
            e.preventDefault();
            
            const targetDatetime = datetimeInput.value;
            if (!targetDatetime) return;

            // UI Loading state
            const originalBtnHtml = predictBtn.innerHTML;
            predictBtn.innerHTML = '<span class="spinner-border spinner-border-sm me-2" role="status" aria-hidden="true"></span>Predicting...';
            predictBtn.disabled = true;

            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify({ datetime: targetDatetime })
                });

                const data = await response.json();

                if (response.ok) {
                    // Update UI with results
                    resCount.textContent = data.predicted_value.toLocaleString();
                    resStatus.textContent = data.demand_status;
                    
                    // Style status text based on demand
                    resStatus.className = 'fw-bold mb-0 ';
                    if (data.demand_status.includes('Low')) resStatus.classList.add('text-success');
                    else if (data.demand_status.includes('Medium')) resStatus.classList.add('text-warning');
                    else resStatus.classList.add('text-danger');

                    // Show panel with animation
                    resultPanel.classList.remove('d-none');
                    
                    // Re-trigger animation
                    resultPanel.style.animation = 'none';
                    resultPanel.offsetHeight; /* trigger reflow */
                    resultPanel.style.animation = null; 
                } else {
                    alert('Error: ' + data.error);
                }
            } catch (error) {
                console.error('Error:', error);
                alert('An error occurred while making the prediction.');
            } finally {
                // Restore button state
                predictBtn.innerHTML = originalBtnHtml;
                predictBtn.disabled = false;
            }
        });
    }

    // Theme Toggle Logic
    const themeToggleBtn = document.getElementById('themeToggle');
    const themeIcon = document.getElementById('themeIcon');
    const htmlElement = document.documentElement;
    
    // Check local storage for theme
    const currentTheme = localStorage.getItem('theme');
    if (currentTheme === 'light') {
        document.body.classList.add('light-theme');
        htmlElement.setAttribute('data-bs-theme', 'light');
        if (themeIcon) themeIcon.classList.replace('bi-moon-stars', 'bi-sun');
        updatePlotlyTheme('light');
    }

    if (themeToggleBtn) {
        themeToggleBtn.addEventListener('click', function(e) {
            e.preventDefault();
            document.body.classList.toggle('light-theme');
            let theme = 'dark';
            if (document.body.classList.contains('light-theme')) {
                theme = 'light';
                htmlElement.setAttribute('data-bs-theme', 'light');
                if (themeIcon) themeIcon.classList.replace('bi-moon-stars', 'bi-sun');
            } else {
                htmlElement.setAttribute('data-bs-theme', 'dark');
                if (themeIcon) themeIcon.classList.replace('bi-sun', 'bi-moon-stars');
            }
            localStorage.setItem('theme', theme);
            updatePlotlyTheme(theme);
        });
    }

    function updatePlotlyTheme(theme) {
        // A slight delay to allow plotly chart to exist if called immediately
        setTimeout(() => {
            const bgColor = theme === 'light' ? 'rgba(255,255,255,0)' : 'rgba(0,0,0,0)';
            const fontColor = theme === 'light' ? '#0f172a' : '#f8fafc';
            const gridColor = theme === 'light' ? 'rgba(0,0,0,0.1)' : 'rgba(255,255,255,0.1)';
            
            const update = {
                'paper_bgcolor': bgColor,
                'plot_bgcolor': bgColor,
                'font.color': fontColor,
                'xaxis.gridcolor': gridColor,
                'yaxis.gridcolor': gridColor
            };
            
            if (document.getElementById('plot_hist') && typeof plotHistData !== 'undefined') Plotly.relayout('plot_hist', update);
            if (document.getElementById('plot_seasonal') && typeof plotSeasonalData !== 'undefined') Plotly.relayout('plot_seasonal', update);
            if (document.getElementById('plot_forecast') && typeof plotForecastData !== 'undefined') Plotly.relayout('plot_forecast', update);
        }, 100);
    }

    // Upload Form Logic
    const uploadForm = document.getElementById('uploadForm');
    const uploadBtn = document.getElementById('uploadBtn');
    
    if (uploadForm) {
        uploadForm.addEventListener('submit', async function(e) {
            e.preventDefault();
            
            const fileInput = document.getElementById('csvFile');
            if (fileInput.files.length === 0) return;
            
            const file = fileInput.files[0];
            const formData = new FormData();
            formData.append('file', file);
            
            const originalBtnHtml = uploadBtn.innerHTML;
            uploadBtn.innerHTML = '<span class="spinner-border spinner-border-sm me-2" role="status" aria-hidden="true"></span>Uploading...';
            uploadBtn.disabled = true;
            
            try {
                const response = await fetch('/upload', {
                    method: 'POST',
                    body: formData
                });
                
                const data = await response.json();
                if (response.ok) {
                    alert(data.success);
                    window.location.reload(); // Reload to show new data
                } else {
                    alert('Error: ' + data.error);
                }
            } catch (error) {
                console.error('Error:', error);
                alert('An error occurred during upload.');
            } finally {
                uploadBtn.innerHTML = originalBtnHtml;
                uploadBtn.disabled = false;
            }
        });
    }

});
