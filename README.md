# Expression Recognition
 
This project uses your webcam to recognize whether your face looks happy, surprised, or neutral. You record your own examples, train a model on them, and then watch it make predictions live. You can also add your own expressions to train the model on.
 
## Background
 
The program uses MediaPipe, a Google library, to find points on your face in each video frame. It also measures blendshapes, which are scores that describe movements such as smiling or raising your eyebrows. A random forest, a model that combines many decision trees, learns to match those scores to your expressions.
 
## Install
 
You will need Python, Git, and a computer with a webcam before you begin these steps.
 
1. Download a copy of the project to your computer.
 
```bash
git clone https://github.com/Chayel-Solar/expression-recognition.git
```
 
   This command creates a new folder named `expression-recognition` that contains the project files.
 
2. Move into the project folder.
 
```bash
cd expression-recognition
```
 
   Your terminal is now inside the folder, and you should run all later commands from here.
 
3. Create a virtual environment, which is a private space for the packages of one project.
 
```bash
python -m venv .venv
```
 
   This command creates a `.venv` folder, and the terminal should finish without showing an error.
 
4. Activate the virtual environment on macOS or Linux.
 
```bash
source .venv/bin/activate
```
 
   On Windows, run `.venv\Scripts\activate` instead, and then look for `(.venv)` in your terminal prompt.
 
5. Install the packages that the project needs.
 
```bash
pip install opencv-python mediapipe pandas numpy scikit-learn matplotlib joblib
```
 
   This command downloads each package, and you should see a success message when it finishes.
 
6. Download the Face Landmarker model from the [MediaPipe Face Landmarker page](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker#models).
 
7. Save the downloaded file in the project folder with the name `face_landmarker.task`.
 
## Usage
 
Run the three scripts in the order below, because each script creates or uses a file for the next one.
 
### Record your expressions
 
1. Start the face tracker.
 
```bash
python face_tracker.py
```
 
   A window named Face Tracker should open and show green points on your face.
 
2. Click the video window so that it can receive your key presses.
 
3. Make an expression and press its key to record one example.
 
   | Key | Expression |
   | --- | --- |
   | `h` | happy |
   | `s` | surprised |
   | `n` | neutral |
 
   The terminal prints the recorded label and the total number of examples saved so far.
 
4. Repeat the previous step until you have many examples of every expression.
 
5. Press `q` to save your examples to `expressions.csv` and close the window.
 
Each new recording session replaces the previous `expressions.csv` file, so make a copy if you want to keep it.
 
### Train the model
 
1. Run the training script.
 
```bash
python train_model.py
```
 
   The terminal shows a classification report, which measures how well the model labels examples held back from training. A chart then shows the ten facial features that mattered most to the model.
 
2. Close the chart window to save the model as `expression_model.pkl`.
 
### Run live recognition
 
1. Start the live program.
 
```bash
python predict_live.py
```
 
   A window should show your predicted expression along with a confidence percentage. The program shows `Uncertain` when the confidence is below 65 percent.
 
2. Press `q` to close the program.
 
### Add your own expressions
 
To track other expressions, edit the `labels` dictionary in `face_tracker.py` and choose a key for each one. Do not use `q`, because that key closes the program. Record new examples and train the model again after making your changes.
