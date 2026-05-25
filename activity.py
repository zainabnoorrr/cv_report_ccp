import cv2
import mediapipe as mp
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from collections import deque
import os
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# CONFIGURATION
# =============================================================================
# Set the path to your video file (must be in the same folder as this script)
VIDEO_PATH = 'poster video.mp4'
# Output file name for the annotated skeleton video
OUTPUT_VIDEO = 'output_skeleton.mp4'
# Process every N-th frame. 1 = all frames, 2 = every other frame (faster)
FRAME_SKIP = 1
# Number of past frames to average when smoothing joint angles
SMOOTH_WINDOW = 5

# Check that the video file actually exists before doing anything else
assert os.path.exists(VIDEO_PATH), (
    f"Video not found: '{VIDEO_PATH}'.  "
    "Place poster_video.mp4 in the same folder as this script."
)
print(f"✅  Video found: {VIDEO_PATH}")


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

# -----------------------------------------------------------------------------
# Function 1: compute_angle
# Purpose: Calculate the interior angle (in degrees) at joint B
#          given three landmark coordinates A, B, C
# -----------------------------------------------------------------------------
def compute_angle(A, B, C):
    """
    Returns the angle (degrees) at point B in the triangle A-B-C.

    How it works:
      1. Form two vectors originating at B: BA = A - B, BC = C - B
      2. Use the dot product formula: cos(angle) = (BA . BC) / (|BA| * |BC|)
      3. Take arccos to get the angle in radians, then convert to degrees

    Returns np.nan if any landmark is missing (not detected by MediaPipe).
    """
    # If any of the three points is missing, return nan (not a number)
    if A is None or B is None or C is None:
        return np.nan

    # Convert to numpy arrays for vector math
    A, B, C = np.array(A), np.array(B), np.array(C)

    # Compute vectors from B to A and from B to C
    BA = A - B
    BC = C - B

    # Dot product divided by product of magnitudes gives cosine of angle
    # Adding 1e-8 prevents division-by-zero for very short vectors
    cosine = np.dot(BA, BC) / (np.linalg.norm(BA) * np.linalg.norm(BC) + 1e-8)

    # Clip to [-1, 1] to handle floating-point rounding errors before arccos
    cosine = np.clip(cosine, -1.0, 1.0)

    # Convert from radians to degrees and return
    return float(np.degrees(np.arccos(cosine)))


# -----------------------------------------------------------------------------
# Function 2: AngleSmoother (class)
# Purpose: Reduce jitter in joint angle values using a moving-average filter.
#          Keeps a separate buffer for each joint (knee, elbow, hip).
# -----------------------------------------------------------------------------
class AngleSmoother:
    """
    Moving-average filter applied independently to each joint angle.

    How it works:
      - Maintains a sliding window (deque) of the last N angle values per joint
      - Each new value is added to the window; oldest value is discarded
      - Returns the mean of the current window as the smoothed angle
    """
    def __init__(self, window=5):
        # window: how many past frames to average (larger = smoother but laggier)
        self.window = window
        # Dictionary: one deque buffer per joint name
        self.buffers = {}

    def smooth(self, name, value):
        """
        Add a new angle value for joint 'name' and return the smoothed angle.
        Skips nan values so missing detections don't corrupt the buffer.
        """
        # Create a new buffer for this joint if first time seeing it
        if name not in self.buffers:
            self.buffers[name] = deque(maxlen=self.window)

        # Only add to buffer if the value is a real number (not nan)
        if not np.isnan(value):
            self.buffers[name].append(value)

        # If buffer is still empty (no valid values yet), return nan
        if len(self.buffers[name]) == 0:
            return np.nan

        # Return the average of all values currently in the sliding window
        return float(np.mean(self.buffers[name]))


# -----------------------------------------------------------------------------
# Function 3: lm_to_px
# Purpose: Convert MediaPipe's normalised (0-1) landmark coordinates
#          to actual pixel coordinates based on frame dimensions
# -----------------------------------------------------------------------------
def lm_to_px(lm, w, h):
    """
    MediaPipe returns landmark x,y as fractions of image width/height.
    Multiply by actual pixel dimensions to get usable (x, y) coordinates.
    """
    return (int(lm.x * w), int(lm.y * h))


# -----------------------------------------------------------------------------
# Function 4: classify_activity
# Purpose: Apply rule-based thresholds to the three smoothed joint angles
#          and return a string label for the current activity
# -----------------------------------------------------------------------------
def classify_activity(knee_angle, elbow_angle, hip_angle):
    """
    Rule-based activity classifier using joint angle thresholds.

    Decision logic:
      1. If any angle is nan → return 'Unknown' (landmark not detected)
      2. knee > 160°   → legs nearly straight → check elbow for arms raised
           elbow > 150° → both arms extended → 'Arms_Raised'
           else         → just standing       → 'Standing'
      3. knee <= 80°   → deep knee bend       → 'Squatting'
      4. 80 < knee <= 160° (partial bend):
           hip < 120°  → torso bent forward   → 'Sitting'
           else        → moving between poses → 'Transitioning'

    Returns a string label for the activity.
    """
    # Step 1: Guard against missing data
    if np.isnan(knee_angle) or np.isnan(hip_angle) or np.isnan(elbow_angle):
        return 'Unknown'

    # Step 2: Legs are straight — person is standing or raising arms
    if knee_angle > 160:
        if elbow_angle > 150:
            return 'Arms_Raised'   # arm extended above shoulder
        return 'Standing'          # normal upright posture

    # Step 3: Deep knee flexion — person is squatting
    elif knee_angle <= 80:
        return 'Squatting'

    # Step 4: Partial knee bend — could be sitting or transitioning
    else:
        if hip_angle < 120:
            return 'Sitting'       # torso inclined → seated pose
        return 'Transitioning'     # mid-movement between activities


print("✅  Helper functions defined.")


# =============================================================================
# TASK 1 — POSE DETECTION, SMOOTHING & SKELETON OVERLAY
# =============================================================================
# Goal: Run MediaPipe on every frame, draw the 33-point skeleton,
#       compute and smooth joint angles, classify the activity,
#       annotate each frame, and save as output_skeleton.mp4

# Step 1a: Initialise MediaPipe Pose model
# -----------------------------------------
# mp.solutions.pose   → the BlazePose model
# mp.solutions.drawing_utils → helper to draw skeleton on frames
mp_pose    = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_styles  = mp.solutions.drawing_styles

# Create the pose detector with:
#   static_image_mode=False → video mode (tracks across frames, faster)
#   model_complexity=1      → balanced accuracy vs speed (0=lite, 2=heavy)
#   smooth_landmarks=True   → MediaPipe's own built-in temporal smoother
#   min_detection_confidence=0.5 → minimum score to detect a person
#   min_tracking_confidence=0.5  → minimum score to keep tracking
pose_model = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Step 1b: Create our custom angle smoother (on top of MediaPipe's own filter)
smoother = AngleSmoother(window=SMOOTH_WINDOW)

# Step 1c: Open the input video and read its properties
cap    = cv2.VideoCapture(VIDEO_PATH)
fps    = cap.get(cv2.CAP_PROP_FPS)           # frames per second
width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"Video: {width}×{height} @ {fps:.1f} fps | {total} frames")

# Step 1d: Set up the output video writer
# mp4v is the codec for .mp4 files
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
writer = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (width, height))

# Step 1e: Initialise lists to store per-frame data for later analysis
frame_indices   = []   # frame numbers
knee_angles     = []   # smoothed knee angle per frame
elbow_angles    = []   # smoothed elbow angle per frame
hip_angles      = []   # smoothed hip angle per frame
activity_labels = []   # classified activity label per frame

# Colour map for each activity label (BGR format for OpenCV)
ACTIVITY_COLORS = {
    'Standing':      (0, 200, 0),     # green
    'Sitting':       (0, 140, 255),   # orange
    'Squatting':     (0, 0, 255),     # red
    'Arms_Raised':   (255, 180, 0),   # cyan-yellow
    'Transitioning': (180, 0, 200),   # purple
    'Unknown':       (120, 120, 120), # grey
}

# Step 1f: Main frame-by-frame processing loop
frame_idx = 0
while cap.isOpened():
    # Read the next frame from the video
    ret, frame = cap.read()
    if not ret:
        break   # end of video

    # Skip frames if FRAME_SKIP > 1 (to speed up processing)
    if frame_idx % FRAME_SKIP != 0:
        frame_idx += 1
        continue

    h, w = frame.shape[:2]

    # Step 1f-i: Convert BGR (OpenCV format) to RGB (MediaPipe format)
    rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    # Run the pose model on this frame
    result = pose_model.process(rgb)

    # Step 1f-ii: Draw skeleton overlay on a copy of the frame
    annotated = frame.copy()
    if result.pose_landmarks:
        # Draw all 33 landmarks and the connections between them
        mp_drawing.draw_landmarks(
            annotated,
            result.pose_landmarks,
            mp_pose.POSE_CONNECTIONS,
            landmark_drawing_spec=mp_drawing.DrawingSpec(
                color=(0, 255, 255), thickness=4, circle_radius=4),   # yellow dots
            connection_drawing_spec=mp_drawing.DrawingSpec(
                color=(255, 255, 0), thickness=2)                      # cyan lines
        )

        # Step 1f-iii: Extract the 33 landmark objects
        lm = result.pose_landmarks.landmark

        # MediaPipe landmark index reference:
        #   11 = Left Shoulder,  12 = Right Shoulder
        #   13 = Left Elbow,     14 = Right Elbow
        #   15 = Left Wrist,     16 = Right Wrist
        #   23 = Left Hip,       24 = Right Hip
        #   25 = Left Knee,      26 = Right Knee
        #   27 = Left Ankle,     28 = Right Ankle

        # Helper: convert landmark index to pixel (x, y)
        def pt(idx): return lm_to_px(lm[idx], w, h)

        # Step 1f-iv: Compute the three joint angles using left-side landmarks
        # Knee angle  → how bent the leg is (hip → knee → ankle)
        raw_knee  = compute_angle(pt(23), pt(25), pt(27))
        # Elbow angle → how bent the arm is (shoulder → elbow → wrist)
        raw_elbow = compute_angle(pt(11), pt(13), pt(15))
        # Hip angle   → torso inclination (shoulder → hip → knee)
        raw_hip   = compute_angle(pt(11), pt(23), pt(25))

    else:
        # No person detected in this frame — set all angles to nan
        raw_knee = raw_elbow = raw_hip = np.nan

    # Step 1f-v: Apply moving-average smoothing to each angle
    s_knee  = smoother.smooth('knee',  raw_knee)
    s_elbow = smoother.smooth('elbow', raw_elbow)
    s_hip   = smoother.smooth('hip',   raw_hip)

    # Step 1f-vi: Classify the current activity using smoothed angles
    activity = classify_activity(s_knee, s_elbow, s_hip)

    # Step 1f-vii: Annotate the frame with text overlay
    color = ACTIVITY_COLORS.get(activity, (255, 255, 255))
    # Activity label at top-left in activity colour
    cv2.putText(annotated, f"Activity: {activity}",
                (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
    # Angle values below the label
    cv2.putText(annotated, f"Knee:{s_knee:.1f}  Elbow:{s_elbow:.1f}  Hip:{s_hip:.1f}",
                (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 2)
    # Frame counter for reference
    cv2.putText(annotated, f"Frame: {frame_idx}",
                (20, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    # Step 1f-viii: Write annotated frame to output video
    writer.write(annotated)

    # Step 1f-ix: Store this frame's data for Task 2 and 3 analysis
    frame_indices.append(frame_idx)
    knee_angles.append(s_knee)
    elbow_angles.append(s_elbow)
    hip_angles.append(s_hip)
    activity_labels.append(activity)

    frame_idx += 1

# Step 1g: Release all resources
cap.release()
writer.release()
pose_model.close()
print(f"✅  Processing complete — {len(frame_indices)} frames analysed.")
print(f"    Annotated video saved → {OUTPUT_VIDEO}")


# Step 1h: Show 4 sample annotated frames as a visual check
cap_out   = cv2.VideoCapture(OUTPUT_VIDEO)
total_out = int(cap_out.get(cv2.CAP_PROP_FRAME_COUNT))

# Pick 4 evenly-spaced positions across the video
sample_positions = [0, total_out // 4, total_out // 2, 3 * total_out // 4]
fig, axes = plt.subplots(1, 4, figsize=(20, 5))
fig.suptitle('Task 1 — Skeleton Overlay (Sample Frames)', fontsize=14, fontweight='bold')

for ax, pos in zip(axes, sample_positions):
    cap_out.set(cv2.CAP_PROP_POS_FRAMES, pos)   # jump to this frame
    ret, frame = cap_out.read()
    if ret:
        # Convert BGR → RGB for matplotlib display
        ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        ax.set_title(f'Frame {pos}', fontsize=10)
    ax.axis('off')

cap_out.release()
plt.tight_layout()
plt.savefig('task1_skeleton_samples.png', dpi=150, bbox_inches='tight')
plt.show()
print("Screenshot saved → task1_skeleton_samples.png")


# =============================================================================
# TASK 2 — JOINT ANGLE COMPUTATION & TRACKING
# =============================================================================
# Goal: Plot how all three joint angles change over time and
#       mark the frames where the activity transitions occur

# Step 2a: Convert stored lists to numpy arrays for easy plotting
frames = np.array(frame_indices)
k_arr  = np.array(knee_angles)
e_arr  = np.array(elbow_angles)
h_arr  = np.array(hip_angles)
acts   = np.array(activity_labels)

# Step 2b: Detect transition frames
# A transition occurs wherever consecutive activity labels differ
transitions = [i for i in range(1, len(acts)) if acts[i] != acts[i - 1]]
print(f"Activity transitions detected at frames: {[frames[t] for t in transitions]}")

# Step 2c: Create a 3-row subplot — one row per joint angle
fig, axes = plt.subplots(3, 1, figsize=(16, 10), sharex=True)
fig.suptitle('Task 2 — Joint Angles Over Time', fontsize=14, fontweight='bold')

# Data for each subplot: (angle array, subplot title, line colour)
angle_data = [
    (k_arr, 'Knee Angle (hip–knee–ankle)',        '#e74c3c'),  # red
    (e_arr, 'Elbow Angle (shoulder–elbow–wrist)', '#2ecc71'),  # green
    (h_arr, 'Hip Angle (shoulder–hip–knee)',      '#3498db'),  # blue
]

for ax, (arr, title, color) in zip(axes, angle_data):
    # Step 2d: Plot the smoothed angle series over frame index
    ax.plot(frames, arr, color=color, linewidth=1.5, label=title)

    # Step 2e: Add vertical orange dashed lines at every activity transition
    for t in transitions:
        ax.axvline(x=frames[t], color='orange', linewidth=1.5,
                   linestyle='--', alpha=0.7,
                   label='Transition' if t == transitions[0] else '')

    ax.set_ylabel('Angle (°)', fontsize=10)
    ax.set_title(title, fontsize=11)
    ax.legend(loc='upper right', fontsize=8)
    ax.set_ylim(0, 200)   # angles range from 0 to 180, give slight margin
    ax.grid(True, alpha=0.3)

axes[-1].set_xlabel('Frame Index', fontsize=10)
plt.tight_layout()
plt.savefig('task2_joint_angles.png', dpi=150, bbox_inches='tight')
plt.show()
print("Plot saved → task2_joint_angles.png")


# =============================================================================
# TASK 3 — RULE-BASED ACTIVITY CLASSIFICATION & ACCURACY
# =============================================================================
# Goal: Visualise per-frame classification, compare against manually labelled
#       ground truth, and compute overall and per-class accuracy

# Step 3a: Define activity list and colour map for visualisation
ACTIVITY_LIST = ['Standing', 'Sitting', 'Squatting', 'Arms_Raised', 'Transitioning', 'Unknown']
COLOR_MAP = {
    'Standing':      '#2ecc71',
    'Sitting':       '#3498db',
    'Squatting':     '#e74c3c',
    'Arms_Raised':   '#f39c12',
    'Transitioning': '#9b59b6',
    'Unknown':       '#95a5a6'
}

# Step 3b: Map string labels to integers (needed for fill_between y-axis)
label_to_int = {lbl: i for i, lbl in enumerate(ACTIVITY_LIST)}
act_numeric  = [label_to_int.get(a, len(ACTIVITY_LIST) - 1) for a in acts]

# Step 3c: Draw a colour-coded timeline of the classifier's output
fig, ax = plt.subplots(figsize=(16, 4))
fig.suptitle('Task 3 — Per-Frame Activity Classification', fontsize=13, fontweight='bold')

# Fill a horizontal band for each consecutive pair of frames
# Each band's vertical position corresponds to the activity label
for i in range(len(frames) - 1):
    act = acts[i]
    y_low  = [label_to_int[act]] * 2      if act in label_to_int else [5] * 2
    y_high = [label_to_int[act] + 0.9] * 2 if act in label_to_int else [5.9] * 2
    ax.fill_between([frames[i], frames[i + 1]], y_low, y_high,
                    color=COLOR_MAP.get(act, '#95a5a6'), alpha=0.85)

# Label the y-axis with activity names instead of numbers
ax.set_yticks(range(len(ACTIVITY_LIST)))
ax.set_yticklabels(ACTIVITY_LIST, fontsize=10)
ax.set_xlabel('Frame Index', fontsize=10)
ax.set_ylabel('Activity', fontsize=10)
ax.grid(axis='x', alpha=0.3)

# Add a legend for the colour coding
patches = [mpatches.Patch(color=COLOR_MAP[a], label=a) for a in ACTIVITY_LIST]
ax.legend(handles=patches, loc='upper right', fontsize=8, ncol=3)
plt.tight_layout()
plt.savefig('task3_classification_timeline.png', dpi=150, bbox_inches='tight')
plt.show()
print("Timeline saved → task3_classification_timeline.png")


# Step 3d: Define manual ground truth segments
# -------------------------------------------------------------------
# IMPORTANT: Edit these ranges to match what actually happens in your video.
# Format: (start_frame, end_frame, 'ActivityLabel')
# Use the Task 2 angle plot and the output video to identify frame ranges.
# -------------------------------------------------------------------
GROUND_TRUTH_SEGMENTS = [
    (0,   120,  'Standing'),    # person is standing at start
    (121, 250,  'Sitting'),     # person sits down
    (251, 370,  'Standing'),    # person stands up again
    (371, 450,  'Arms_Raised'), # person raises arms
    # Add more segments here to cover all 1028 frames for best accuracy
]


def build_gt_array(segments, frame_indices):
    """
    Convert the ground truth segment list into a per-frame label array.
    Frames not covered by any segment are labelled 'Unknown' (excluded from accuracy).
    """
    gt = ['Unknown'] * len(frame_indices)
    for start, end, label in segments:
        for i, f in enumerate(frame_indices):
            if start <= f <= end:
                gt[i] = label
    return np.array(gt)


# Step 3e: Build the ground truth array aligned to processed frame indices
gt_labels = build_gt_array(GROUND_TRUTH_SEGMENTS, list(frames))

# Step 3f: Compute accuracy — only on frames that have a GT label
valid = gt_labels != 'Unknown'   # boolean mask; excludes unlabelled frames
if valid.sum() == 0:
    print("⚠️  No valid GT frames — update GROUND_TRUTH_SEGMENTS above.")
else:
    # Count frames where predicted label matches ground truth
    correct  = np.sum(acts[valid] == gt_labels[valid])
    total_v  = valid.sum()
    accuracy = correct / total_v * 100

    print(f"\n{'='*45}")
    print(f"  Classification Accuracy: {accuracy:.2f}%")
    print(f"  Correct  : {correct} / {total_v} frames")
    print(f"{'='*45}\n")

    # Step 3g: Per-class accuracy breakdown
    unique_acts = sorted(set(gt_labels[valid]))
    print(f"{'Activity':<18} {'GT Frames':>10} {'Correct':>10} {'Acc (%)':>10}")
    print('-' * 52)
    for act in unique_acts:
        mask_a = (gt_labels == act) & valid   # frames belonging to this class
        n_gt   = mask_a.sum()
        n_ok   = np.sum(acts[mask_a] == gt_labels[mask_a])
        print(f"{act:<18} {n_gt:>10} {n_ok:>10} {(n_ok / n_gt * 100 if n_gt else 0):>9.1f}%")


# Step 3h: Side-by-side bar charts — predicted vs ground truth distribution
from collections import Counter

pred_counts = Counter(acts)   # count how many frames each activity was predicted

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Task 3 — Activity Distribution', fontsize=13, fontweight='bold')

# Left chart: what the classifier predicted
labels_p = list(pred_counts.keys())
values_p = list(pred_counts.values())
colors_p = [COLOR_MAP.get(l, '#95a5a6') for l in labels_p]
axes[0].bar(labels_p, values_p, color=colors_p, edgecolor='black')
axes[0].set_title('Predicted (Classifier Output)', fontsize=11)
axes[0].set_ylabel('Frame Count')
axes[0].tick_params(axis='x', rotation=20)

# Right chart: what was manually labelled (ground truth)
gt_counts = Counter(gt_labels[gt_labels != 'Unknown'])
if gt_counts:
    labels_g = list(gt_counts.keys())
    values_g = list(gt_counts.values())
    colors_g = [COLOR_MAP.get(l, '#95a5a6') for l in labels_g]
    axes[1].bar(labels_g, values_g, color=colors_g, edgecolor='black')
    axes[1].set_title('Ground Truth (Manually Labelled)', fontsize=11)
    axes[1].set_ylabel('Frame Count')
    axes[1].tick_params(axis='x', rotation=20)
else:
    axes[1].text(0.5, 0.5, 'Update GT segments to\nsee this chart',
                 ha='center', va='center', transform=axes[1].transAxes, fontsize=12)

plt.tight_layout()
plt.savefig('task3_distribution.png', dpi=150, bbox_inches='tight')
plt.show()
print("Chart saved → task3_distribution.png")
