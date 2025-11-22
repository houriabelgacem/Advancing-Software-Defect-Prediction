var uploadedAndTrainedData = {};

$(document).ready(function () {
    var currentPage = 1;
    var rowsPerPage = 5;
    var data = []; // Store uploaded data

    function displayUploadedData(data, page, rowsPerPage) {
        var dataVisualizationArea = $('#dataVisualizationArea');
        dataVisualizationArea.empty(); // Clear previous data

        // Extract the first 13 columns from the data
        var truncatedData = data.map(function (row) {
            var truncatedRow = {};
            var keys = Object.keys(row).slice(0, 13); // Get the first 13 keys (column names)
            keys.forEach(function (key) {
                truncatedRow[key] = row[key];
            });
            return truncatedRow;
        });

        // Calculate start and end index for the current page
        var startIndex = (page - 1) * rowsPerPage;
        var endIndex = Math.min(startIndex + rowsPerPage, truncatedData.length);

        // Create a table to display the data
        var table = $('<table class="table table-striped">');
        var thead = $('<thead>').appendTo(table);
        var tbody = $('<tbody>').appendTo(table);

        // Add table headers
        var headers = Object.keys(truncatedData[0]);
        var headerRow = $('<tr>').appendTo(thead);
        headers.forEach(function (header) {
            $('<th>').text(header).appendTo(headerRow);
        });

        // Add table rows with data for the current page
        for (var i = startIndex; i < endIndex; i++) {
            var row = truncatedData[i];
            var tableRow = $('<tr>').appendTo(tbody);
            headers.forEach(function (header) {
                $('<td>').text(row[header]).appendTo(tableRow);
            });
        }

        // Append the table to the visualization area
        dataVisualizationArea.append(table);


    }

    // Display extracted metrics
    function displayExtractedMetrics(metrics) {
        $('#metricsResults').html('<pre>' + JSON.stringify(metrics, null, 2) + '</pre>');
    }

    // Upload button click event
    $("#uploadDataSidebar").click(function () {
        $('#uploadForm').trigger('submit'); // Trigger form submission
    });

    // Extract button click event
    $("#extractMetricsSidebar").click(function () {
        $('#extractMetricsForm').trigger('submit'); // Trigger form submission
    });

    // Upload Form Submission
    $('#uploadForm').submit(function (event) {
        event.preventDefault();
        var formData = new FormData($(this)[0]);

        $.ajax({
            url: '/upload_data',
            type: 'POST',
            data: formData,
            processData: false,
            contentType: false,
            success: function (response) {
                console.log(response);
                if (response.message === 'File uploaded successfully.') {
                    data = response.data; // Store uploaded data
                    displayUploadedData(data, 1, rowsPerPage); // Display uploaded data
                } else {
                    alert('Error occurred while uploading file.');
                }
            },
            error: function (error) {
                console.error(error);
                alert('Error occurred while uploading file.');
            }
        });
    });



    $("#trainModel").click(function (event) {
        event.preventDefault(); // Prevent default form submission
        $('html, body').animate({
            scrollTop: $("#test_instance").offset().top
        }, 800);
        // Get the train size percentage from user input
        var trainSizePercentage = parseFloat($("#trainSizePercentage").val()) / 100; // Convert percentage to decimal

        // Get selected classifiers
        var selectedClassifiers = [];
        $("input[name='classifier']:checked").each(function () {
            selectedClassifiers.push($(this).val());
        });

        // Get selected techniques
        var selectedTechniques = [];
        $("input[name='technique']:checked").each(function () {
            selectedTechniques.push($(this).val());
        });

        // Get the train size percentage from user input
        var trainSizePercentage = parseFloat($("#trainSizePercentage").val()) / 100; // Convert percentage to decimal

        // Prepare data for training
        var requestData = {
            filename: $('#file').prop('files')[0].name,
            classifiers: selectedClassifiers, // Updated to use 'classifiers' instead of 'classifier'
            techniques: selectedTechniques,
            train_size: trainSizePercentage // Add train_size parameter
        };

        // Print requestData to console
        console.log("Request Data:", requestData);

        $.ajax({
            url: '/train_model',
            type: 'POST',
            contentType: 'application/json',
            data: JSON.stringify(requestData),
            success: function (response) {
                console.log(response);
                if (response.success) {
                    var results = response.results;
                    var bestAccuracy = 0;
                    var bestClassifier = '';
                    var bestTechnique = '';

                    // Iterate through results to find the best classifier and technique
                    $.each(results, function (classifierTechnique, result) {
                        var classifier = classifierTechnique.split(" - ")[0];
                        var technique = classifierTechnique.split(" - ")[1];
                        var metrics = result.metrics;

                        // Calculate the average of all metrics to determine the best model
                        var averageMetric = (metrics.accuracy + metrics.precision + metrics.recall + metrics.f1) / 4;

                        // Update best classifier and technique if current model is better
                        if (averageMetric > bestAccuracy) {
                            bestAccuracy = averageMetric;
                            bestClassifier = classifier;
                            bestTechnique = technique;
                        }

                        var metricsHTML = `<h2>${classifier} - ${technique}</h2>
                        <p>Accuracy: ${metrics.accuracy}</p>
                        <p>Precision: ${metrics.precision}</p>
                        <p>Recall: ${metrics.recall}</p>
                        <p>F1 Score: ${metrics.f1}</p>`;

                        $("#evaluationResults").append(metricsHTML);

                        // Display histogram for metrics
                        displayHistograms(metrics, classifier, technique);

                    });

                    // Display the best classifier and technique
                    $("#bestClassifier").text("Best Classifier: " + bestClassifier);
                    $("#bestTechnique").text("Best Technique: " + bestTechnique);
                } else {
                    alert('Error occurred while training model: ' + response.message);
                }
            },
            error: function (error) {
                console.error(error);
                alert('Error occurred while training model.');
            }
        });

    });

    function displayHistograms(metrics, classifier, technique) {
        // Create a canvas element for the histogram
        var canvasId = classifier.replace(/\s+/g, '') + "-" + technique.replace(/\s+/g, '') + "-metrics";
        var canvas = $("<canvas>").attr("id", canvasId).addClass("metric-histogram");
        $("#histograms").append(canvas);

        // Create data arrays for the metrics
        var labels = Object.keys(metrics);
        var data = Object.values(metrics);

        // Create a histogram for all metrics using Chart.js
        var ctx = document.getElementById(canvasId).getContext('2d');
        var chart = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [{
                    label: 'Metrics',
                    data: data,
                    backgroundColor: [
                        'rgba(255, 99, 132, 0.5)',
                        'rgba(54, 162, 235, 0.5)',
                        'rgba(255, 206, 86, 0.5)',
                        'rgba(75, 192, 192, 0.5)'
                    ],
                    borderColor: [
                        'rgba(255, 99, 132, 1)',
                        'rgba(54, 162, 235, 1)',
                        'rgba(255, 206, 86, 1)',
                        'rgba(75, 192, 192, 1)'
                    ],
                    borderWidth: 1
                }]
            },
            options: {
                scales: {
                    y: {
                        beginAtZero: true
                    }
                },
                plugins: {
                    title: {
                        display: true,
                        text: classifier + ' - ' + technique,
                        position: 'bottom' // Set position to bottom for title after the chart
                    }
                }
            }
        });
    }
    $("#testInstance").click(function (event) {
        event.preventDefault(); // Prevent default form submission

        $('html, body').animate({
            scrollTop: $("#test_instance").offset().top
        }, 800);

        // Ensure that a file has been selected for testing
        var fileInput = $('#file')[0];
        if (!fileInput.files || !fileInput.files[0]) {
            alert("Please select a file to test the instance.");
            return;
        }

        // Prepare form data for uploading the file
        var formData = new FormData();
        formData.append('file', fileInput.files[0]);

        // Upload the file
        $.ajax({
            url: '/upload_data',
            type: 'POST',
            data: formData,
            processData: false,
            contentType: false,
            success: function (response) {
                console.log(response);
                if (response.message === 'File uploaded successfully.') {
                    // Now that the file is uploaded, proceed to test the instance
                    var requestData = {
                        filename: response.filename,
                        classifiers: [], // Add selected classifiers here
                        techniques: [] // Add selected techniques here
                    };

                    // Get selected classifiers
                    $("input[name='classifier']:checked").each(function () {
                        requestData.classifiers.push($(this).val());
                    });

                    // Get selected techniques
                    $("input[name='technique']:checked").each(function () {
                        requestData.techniques.push($(this).val());
                    });

                    $.ajax({
                        url: '/test_instance',
                        type: 'POST',
                        contentType: 'application/json',
                        data: JSON.stringify(requestData),
                        success: function (response) {
                            console.log(response);
                            if (response.results) {
                                // Clear previous ROC curve figures and prediction values
                                $("#roc_curve").empty();
                                $("#predictionResults").empty();

                                // Iterate through results to display ROC curve figures and prediction values
                                for (var classifierTechnique in response.results) {
                                    var result = response.results[classifierTechnique];

                                    // Display the ROC curve figure
                                    createRocCurveFigure(result.roc_curve, classifierTechnique.replace(/\s+/g, '') + "-roc-curve");

                                    // Display prediction values in a table with borders
                                    var predictionsTable = "<h3>" + classifierTechnique + " Predictions:</h3>";
                                    predictionsTable += "<table class='table table-bordered'><thead><tr><th>Instance</th><th>Prediction</th></tr></thead><tbody>";
                                    for (var i = 0; i < result.predictions.length; i++) {
                                        predictionsTable += "<tr><td>Instance " + i + "</td><td>" + result.predictions[i] + "</td></tr>";
                                    }
                                    predictionsTable += "</tbody></table>";
                                    $("#predictionResults").append(predictionsTable);
                                }
                            } else {
                                alert('Error occurred while testing instance: ' + response.error);
                            }
                        },
                        error: function (xhr, status, error) {
                            console.error(xhr.responseText);
                            alert('Error occurred while testing instance: ' + error);
                        }
                    });
                } else {
                    alert('Error occurred while uploading file.');
                }
            },
            error: function (xhr, status, error) {
                console.error(xhr.responseText);
                alert('Error occurred while uploading file: ' + error);
            }
        });
    });




    function createRocCurveFigure(rocCurve, classifier, technique, canvasId) {
        var canvas = document.createElement('canvas');
        canvas.id = canvasId;
        document.getElementById('roc_curve').appendChild(canvas);

        var ctx = canvas.getContext('2d');

        var chart = new Chart(ctx, {
            type: 'line', // Use 'line' type for ROC curve
            data: {
                labels: rocCurve.fpr,
                datasets: [{
                    label: 'ROC Curve',
                    data: rocCurve.tpr,
                    borderWidth: 1,
                    borderColor: '#1286a3',
                    backgroundColor: 'transparent'
                }]
            },
            options: {
                plugins: {
                    title: {
                        display: true,
                        text: 'ROC Curve',
                        font: {
                            size: 16
                        }
                    },
                    tooltip: {
                        callbacks: {
                            label: function (context) {
                                return '(' + context.dataset.label + '): (' + context.parsed.x.toFixed(2) + ', ' + context.parsed.y.toFixed(2) + ')';
                            }
                        }
                    }
                },
                scales: {
                    x: {
                        title: {
                            display: true,
                            text: 'False Positive Rate (FPR)',
                            font: {
                                size: 14
                            }
                        }
                    },
                    y: {
                        title: {
                            display: true,
                            text: 'True Positive Rate (TPR)',
                            font: {
                                size: 14
                            }
                        }
                    }
                }
            }
        });
    }


});
