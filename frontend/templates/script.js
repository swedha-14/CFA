document.getElementById('feedbackForm').addEventListener('submit', function(event) {
    // 1. Prevent the default form submission (which reloads the page)
    event.preventDefault();

    const feedbackInput = document.getElementById('feedbackText').value;
    const resultArea = document.getElementById('sentimentResult');
    const summaryArea = document.getElementById('summaryResult');
    const button = document.getElementById('analyzeButton');

    // 2. Simple validation and UI update
    if (!feedbackInput.trim()) {
        resultArea.textContent = "Please enter some feedback.";
        summaryArea.textContent = "";
        return;
    }

    resultArea.textContent = "Analyzing... Please wait.";
    summaryArea.textContent = "";
    button.disabled = true;

    // 3. Define the data structure to send to the server
    const dataToSend = {
        feedback: feedbackInput
    };

    // 4. ***The most important part: The API Call***
    // You MUST replace 'YOUR_SERVER_API_ENDPOINT' with the actual URL 
    // of your running backend server (e.g., http://localhost:5000/analyze)
    const API_ENDPOINT = 'YOUR_SERVER_API_ENDPOINT'; 

    fetch(API_ENDPOINT, {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
        },
        body: JSON.stringify(dataToSend),
    })
    .then(response => {
        // Check if the response was successful
        if (!response.ok) {
            throw new Error(`Server responded with status: ${response.status}`);
        }
        return response.json(); // Assuming your server sends back JSON
    })
    .then(data => {
        // 5. Update the UI with the AI results
        // The structure of 'data' depends entirely on your server's response.
        // Example: your server sends back { sentiment: "Positive", summary: "..." }
        
        resultArea.textContent = `Sentiment: ${data.sentiment || 'N/A'}`;
        summaryArea.textContent = `Summary: ${data.summary || 'No summary provided'}`;
    })
    .catch(error => {
        // 6. Handle any network or server errors
        console.error('Error during analysis:', error);
        resultArea.textContent = `Error: Could not connect to the analysis server.`;
        summaryArea.textContent = `Check your server URL and make sure your backend is running.`;
    })
    .finally(() => {
        button.disabled = false; // Re-enable the button
    });
});