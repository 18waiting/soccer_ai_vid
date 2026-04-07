import argparse
import csv
from collections import defaultdict, deque
from enum import Enum
from typing import Deque, Dict, Iterator, List, Optional, TextIO, Tuple

import os
import cv2
import numpy as np
import supervision as sv
from tqdm import tqdm
from ultralytics import YOLO

from src.sports.annotators.soccer import draw_pitch, draw_points_on_pitch
from src.sports.common.ball import BallTracker, BallAnnotator
from src.sports.common.team import TeamClassifier
from src.sports.common.view import ViewTransformer
from src.sports.configs.soccer import SoccerPitchConfiguration

PARENT_DIR = os.path.dirname(os.path.abspath(__file__))
PLAYER_DETECTION_MODEL_PATH = os.path.join(PARENT_DIR, 'data/football-player-detection.pt')
PITCH_DETECTION_MODEL_PATH = os.path.join(PARENT_DIR, 'data/football-pitch-detection.pt')
BALL_DETECTION_MODEL_PATH = os.path.join(PARENT_DIR, 'data/football-ball-detection.pt')

BALL_CLASS_ID = 0
GOALKEEPER_CLASS_ID = 1
PLAYER_CLASS_ID = 2
REFEREE_CLASS_ID = 3

STRIDE = 60
DEFAULT_PLAYER_IMGSZ = 960
DEFAULT_MAX_CROPS = 1500
TEAM_SMOOTHING_WINDOW = 15
POSSSESSION_DISTANCE_THRESHOLD_PX = 120
MIN_PITCH_KEYPOINTS = 4
MIN_CROP_CONFIDENCE = 0.35
MIN_CROP_AREA = 1400
MIN_CROP_WIDTH = 14
MIN_CROP_HEIGHT = 20
CONFIG = SoccerPitchConfiguration()

COLORS = ['#FF1493', '#00BFFF', '#FF6347', '#FFD700']
VERTEX_LABEL_ANNOTATOR = sv.VertexLabelAnnotator(
    color=[sv.Color.from_hex(color) for color in CONFIG.colors],
    text_color=sv.Color.from_hex('#FFFFFF'),
    border_radius=5,
    text_thickness=1,
    text_scale=0.5,
    text_padding=5,
)
EDGE_ANNOTATOR = sv.EdgeAnnotator(
    color=sv.Color.from_hex('#FF1493'),
    thickness=2,
    edges=CONFIG.edges,
)
TRIANGLE_ANNOTATOR = sv.TriangleAnnotator(
    color=sv.Color.from_hex('#FF1493'),
    base=20,
    height=15,
)
BOX_ANNOTATOR = sv.BoxAnnotator(
    color=sv.ColorPalette.from_hex(COLORS),
    thickness=2
)
ELLIPSE_ANNOTATOR = sv.EllipseAnnotator(
    color=sv.ColorPalette.from_hex(COLORS),
    thickness=2
)
BOX_LABEL_ANNOTATOR = sv.LabelAnnotator(
    color=sv.ColorPalette.from_hex(COLORS),
    text_color=sv.Color.from_hex('#FFFFFF'),
    text_padding=5,
    text_thickness=1,
)
ELLIPSE_LABEL_ANNOTATOR = sv.LabelAnnotator(
    color=sv.ColorPalette.from_hex(COLORS),
    text_color=sv.Color.from_hex('#FFFFFF'),
    text_padding=5,
    text_thickness=1,
    text_position=sv.Position.BOTTOM_CENTER,
)


class TeamSmoother:
    def __init__(self, window_size: int = TEAM_SMOOTHING_WINDOW) -> None:
        self.window_size = window_size
        self.history: Dict[int, Deque[int]] = defaultdict(
            lambda: deque(maxlen=window_size)
        )

    def smooth(
        self,
        tracker_ids: np.ndarray,
        raw_team_ids: np.ndarray
    ) -> np.ndarray:
        if len(raw_team_ids) == 0:
            return raw_team_ids.astype(int)
        smoothed_team_ids: List[int] = []
        has_tracker = tracker_ids is not None and len(tracker_ids) == len(raw_team_ids)
        for idx, raw_team_id in enumerate(raw_team_ids.astype(int)):
            if has_tracker and tracker_ids[idx] is not None:
                tracker_id = int(tracker_ids[idx])
                track_history = self.history[tracker_id]
                track_history.append(int(raw_team_id))
                values, counts = np.unique(np.array(track_history), return_counts=True)
                smoothed_team_ids.append(int(values[np.argmax(counts)]))
            else:
                smoothed_team_ids.append(int(raw_team_id))
        return np.array(smoothed_team_ids, dtype=int)


class Mode(Enum):
    """
    Enum class representing different modes of operation for Soccer AI video analysis.
    """
    PITCH_DETECTION = 'PITCH_DETECTION'
    PLAYER_DETECTION = 'PLAYER_DETECTION'
    BALL_DETECTION = 'BALL_DETECTION'
    PLAYER_TRACKING = 'PLAYER_TRACKING'
    TEAM_CLASSIFICATION = 'TEAM_CLASSIFICATION'
    RADAR = 'RADAR'


def get_crops(frame: np.ndarray, detections: sv.Detections) -> List[np.ndarray]:
    """
    Extract crops from the frame based on detected bounding boxes.

    Args:
        frame (np.ndarray): The frame from which to extract crops.
        detections (sv.Detections): Detected objects with bounding boxes.

    Returns:
        List[np.ndarray]: List of cropped images.
    """
    return [sv.crop_image(frame, xyxy) for xyxy in detections.xyxy]


def get_detection_confidence(detections: sv.Detections) -> np.ndarray:
    if detections.confidence is None:
        return np.ones(len(detections), dtype=float)
    return detections.confidence


def filter_detections_for_team_fit(detections: sv.Detections) -> sv.Detections:
    if len(detections) == 0:
        return detections
    conf = get_detection_confidence(detections)
    xyxy = detections.xyxy
    widths = xyxy[:, 2] - xyxy[:, 0]
    heights = xyxy[:, 3] - xyxy[:, 1]
    areas = widths * heights
    keep = (
        (conf >= MIN_CROP_CONFIDENCE) &
        (areas >= MIN_CROP_AREA) &
        (widths >= MIN_CROP_WIDTH) &
        (heights >= MIN_CROP_HEIGHT)
    )
    return detections[keep]


def select_most_confident_ball(detections: sv.Detections) -> sv.Detections:
    if len(detections) <= 1:
        return detections
    conf = get_detection_confidence(detections)
    return detections[[int(np.argmax(conf))]]


def estimate_possession(
    players: sv.Detections,
    players_team_id: np.ndarray,
    ball: sv.Detections,
    distance_threshold: float = POSSSESSION_DISTANCE_THRESHOLD_PX
) -> Tuple[Optional[int], Optional[int]]:
    if len(players) == 0 or len(ball) == 0 or len(players_team_id) == 0:
        return None, None
    ball_xy = ball.get_anchors_coordinates(sv.Position.CENTER)[0]
    players_xy = players.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
    if len(players_xy) == 0:
        return None, None
    distances = np.linalg.norm(players_xy - ball_xy, axis=1)
    closest_idx = int(np.argmin(distances))
    if float(distances[closest_idx]) > distance_threshold:
        return None, None
    owner_tracker = None
    if players.tracker_id is not None and len(players.tracker_id) > closest_idx:
        owner_tracker = int(players.tracker_id[closest_idx])
    return int(players_team_id[closest_idx]), owner_tracker


def format_labels(
    detections: sv.Detections,
    team_lookup: Optional[np.ndarray] = None
) -> List[str]:
    labels: List[str] = []
    confidence = get_detection_confidence(detections)
    for i, class_id in enumerate(detections.class_id.astype(int)):
        tracker_id = None
        if detections.tracker_id is not None and len(detections.tracker_id) > i:
            tracker_id = detections.tracker_id[i]
        if class_id == PLAYER_CLASS_ID:
            team_text = "T?"
            if team_lookup is not None and len(team_lookup) > i:
                team_text = f"T{int(team_lookup[i])}"
            labels.append(f"P {team_text} #{tracker_id if tracker_id is not None else '?'}")
        elif class_id == GOALKEEPER_CLASS_ID:
            team_text = "T?"
            if team_lookup is not None and len(team_lookup) > i:
                team_text = f"T{int(team_lookup[i])}"
            labels.append(f"GK {team_text} #{tracker_id if tracker_id is not None else '?'}")
        elif class_id == REFEREE_CLASS_ID:
            labels.append(f"REF #{tracker_id if tracker_id is not None else '?'}")
        elif class_id == BALL_CLASS_ID:
            labels.append(f"BALL {confidence[i]:.2f}")
        else:
            labels.append(f"C{class_id} #{tracker_id if tracker_id is not None else '?'}")
    return labels


def draw_stats_panel(
    frame: np.ndarray,
    team0_count: int,
    team1_count: int,
    goalkeeper_count: int,
    referee_count: int,
    ball_detected: bool,
    possession_team: Optional[int],
    owner_tracker_id: Optional[int],
    valid_pitch_keypoints: Optional[int] = None
) -> np.ndarray:
    panel_lines = [
        f"Team 0: {team0_count}",
        f"Team 1: {team1_count}",
        f"Goalkeepers: {goalkeeper_count}",
        f"Referees: {referee_count}",
        f"Ball detected: {'Yes' if ball_detected else 'No'}",
        f"Possession: Team {possession_team}" if possession_team is not None else "Possession: Unknown",
    ]
    if owner_tracker_id is not None:
        panel_lines.append(f"Owner: #{owner_tracker_id}")
    if valid_pitch_keypoints is not None:
        panel_lines.append(f"Pitch KP: {valid_pitch_keypoints}")
    x, y = 14, 26
    line_h = 22
    panel_h = 12 + line_h * len(panel_lines)
    cv2.rectangle(frame, (8, 8), (280, 8 + panel_h), (15, 15, 15), -1)
    cv2.rectangle(frame, (8, 8), (280, 8 + panel_h), (80, 80, 80), 1)
    for line in panel_lines:
        cv2.putText(frame, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (245, 245, 245), 1, cv2.LINE_AA)
        y += line_h
    return frame


def write_frame_csv_rows(
    writer: csv.writer,
    frame_idx: int,
    detections: sv.Detections,
    team_lookup: Optional[np.ndarray],
    possession_team: Optional[int],
    owner_tracker_id: Optional[int],
    pitch_points: Optional[np.ndarray] = None
) -> None:
    image_points = detections.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
    for i, class_id in enumerate(detections.class_id.astype(int)):
        tracker_id = ""
        if detections.tracker_id is not None and len(detections.tracker_id) > i:
            tracker_id = str(detections.tracker_id[i])
        team_id = ""
        if team_lookup is not None and len(team_lookup) > i and int(team_lookup[i]) >= 0:
            team_id = str(int(team_lookup[i]))
        pitch_x = ""
        pitch_y = ""
        if pitch_points is not None and len(pitch_points) > i:
            pitch_x = f"{float(pitch_points[i][0]):.2f}"
            pitch_y = f"{float(pitch_points[i][1]):.2f}"
        writer.writerow([
            frame_idx,
            class_id,
            tracker_id,
            team_id,
            f"{float(image_points[i][0]):.2f}",
            f"{float(image_points[i][1]):.2f}",
            pitch_x,
            pitch_y,
            "" if possession_team is None else possession_team,
            "" if owner_tracker_id is None else owner_tracker_id,
        ])


def resolve_goalkeepers_team_id(
    players: sv.Detections,
    players_team_id: np.array,
    goalkeepers: sv.Detections
) -> np.ndarray:
    """
    Resolve the team IDs for detected goalkeepers based on the proximity to team
    centroids.

    Args:
        players (sv.Detections): Detections of all players.
        players_team_id (np.array): Array containing team IDs of detected players.
        goalkeepers (sv.Detections): Detections of goalkeepers.

    Returns:
        np.ndarray: Array containing team IDs for the detected goalkeepers.

    This function calculates the centroids of the two teams based on the positions of
    the players. Then, it assigns each goalkeeper to the nearest team's centroid by
    calculating the distance between each goalkeeper and the centroids of the two teams.
    """

    if len(goalkeepers) == 0:
        return np.array([], dtype=int)
    if len(players) == 0 or len(players_team_id) == 0:
        return np.zeros(len(goalkeepers), dtype=int)

    goalkeepers_xy = goalkeepers.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
    players_xy = players.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
    team_0_points = players_xy[players_team_id == 0]
    team_1_points = players_xy[players_team_id == 1]
    team_0_centroid = team_0_points.mean(axis=0) if len(team_0_points) > 0 else None
    team_1_centroid = team_1_points.mean(axis=0) if len(team_1_points) > 0 else None

    if team_0_centroid is None and team_1_centroid is None:
        return np.zeros(len(goalkeepers), dtype=int)
    if team_0_centroid is None:
        return np.ones(len(goalkeepers), dtype=int)
    if team_1_centroid is None:
        return np.zeros(len(goalkeepers), dtype=int)

    goalkeepers_team_id = []
    for goalkeeper_xy in goalkeepers_xy:
        dist_0 = np.linalg.norm(goalkeeper_xy - team_0_centroid)
        dist_1 = np.linalg.norm(goalkeeper_xy - team_1_centroid)
        goalkeepers_team_id.append(0 if dist_0 < dist_1 else 1)
    return np.array(goalkeepers_team_id, dtype=int)


def render_radar(
    detections: sv.Detections,
    keypoints: sv.KeyPoints,
    color_lookup: np.ndarray,
    last_transformer: Optional[ViewTransformer]
) -> Tuple[Optional[np.ndarray], Optional[ViewTransformer], int]:
    mask = (keypoints.xy[0][:, 0] > 1) & (keypoints.xy[0][:, 1] > 1)
    valid_keypoints = int(np.sum(mask))
    transformer = None
    if valid_keypoints >= MIN_PITCH_KEYPOINTS:
        try:
            transformer = ViewTransformer(
                source=keypoints.xy[0][mask].astype(np.float32),
                target=np.array(CONFIG.vertices)[mask].astype(np.float32)
            )
            last_transformer = transformer
        except ValueError:
            transformer = None
    if transformer is None:
        transformer = last_transformer
    if transformer is None:
        return None, last_transformer, valid_keypoints

    xy = detections.get_anchors_coordinates(anchor=sv.Position.BOTTOM_CENTER)
    try:
        transformed_xy = transformer.transform_points(points=xy)
    except ValueError:
        return None, last_transformer, valid_keypoints

    radar = draw_pitch(config=CONFIG)
    radar = draw_points_on_pitch(
        config=CONFIG, xy=transformed_xy[color_lookup == 0],
        face_color=sv.Color.from_hex(COLORS[0]), radius=20, pitch=radar)
    radar = draw_points_on_pitch(
        config=CONFIG, xy=transformed_xy[color_lookup == 1],
        face_color=sv.Color.from_hex(COLORS[1]), radius=20, pitch=radar)
    radar = draw_points_on_pitch(
        config=CONFIG, xy=transformed_xy[color_lookup == 2],
        face_color=sv.Color.from_hex(COLORS[2]), radius=20, pitch=radar)
    radar = draw_points_on_pitch(
        config=CONFIG, xy=transformed_xy[color_lookup == 3],
        face_color=sv.Color.from_hex(COLORS[3]), radius=20, pitch=radar)
    return radar, last_transformer, valid_keypoints


def run_pitch_detection(source_video_path: str, device: str) -> Iterator[np.ndarray]:
    """
    Run pitch detection on a video and yield annotated frames.

    Args:
        source_video_path (str): Path to the source video.
        device (str): Device to run the model on (e.g., 'cpu', 'cuda').

    Yields:
        Iterator[np.ndarray]: Iterator over annotated frames.
    """
    pitch_detection_model = YOLO(PITCH_DETECTION_MODEL_PATH).to(device=device)
    frame_generator = sv.get_video_frames_generator(source_path=source_video_path)
    for frame in frame_generator:
        result = pitch_detection_model(frame, verbose=False)[0]
        keypoints = sv.KeyPoints.from_ultralytics(result)

        annotated_frame = frame.copy()
        annotated_frame = EDGE_ANNOTATOR.annotate(annotated_frame, keypoints)
        annotated_frame = VERTEX_LABEL_ANNOTATOR.annotate(
            annotated_frame, keypoints, CONFIG.labels)
        valid_keypoints = int(np.sum((keypoints.xy[0][:, 0] > 1) & (keypoints.xy[0][:, 1] > 1)))
        cv2.putText(
            annotated_frame,
            f"Pitch keypoints: {valid_keypoints}",
            (14, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )
        yield annotated_frame


def run_player_detection(
    source_video_path: str,
    device: str,
    player_imgsz: int
) -> Iterator[np.ndarray]:
    """
    Run player detection on a video and yield annotated frames.

    Args:
        source_video_path (str): Path to the source video.
        device (str): Device to run the model on (e.g., 'cpu', 'cuda').

    Yields:
        Iterator[np.ndarray]: Iterator over annotated frames.
    """

    player_detection_model = YOLO(PLAYER_DETECTION_MODEL_PATH).to(device=device)
    frame_generator = sv.get_video_frames_generator(source_path=source_video_path)
    for frame in frame_generator:
        result = player_detection_model(frame, imgsz=player_imgsz, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(result)

        annotated_frame = frame.copy()
        annotated_frame = BOX_ANNOTATOR.annotate(annotated_frame, detections)
        annotated_frame = BOX_LABEL_ANNOTATOR.annotate(annotated_frame, detections)
        yield annotated_frame


def run_ball_detection(source_video_path: str, device: str) -> Iterator[np.ndarray]:
    """
    Run ball detection on a video and yield annotated frames.

    Args:
        source_video_path (str): Path to the source video.
        device (str): Device to run the model on (e.g., 'cpu', 'cuda').

    Yields:
        Iterator[np.ndarray]: Iterator over annotated frames.
    """
    ball_detection_model = YOLO(BALL_DETECTION_MODEL_PATH).to(device=device)
    frame_generator = sv.get_video_frames_generator(source_path=source_video_path)
    ball_tracker = BallTracker(buffer_size=20)
    ball_annotator = BallAnnotator(radius=6, buffer_size=10)

    def callback(image_slice: np.ndarray) -> sv.Detections:
        result = ball_detection_model(image_slice, imgsz=640, verbose=False)[0]
        return sv.Detections.from_ultralytics(result)

    slicer = sv.InferenceSlicer(
        callback=callback,
        overlap_filter_strategy=sv.OverlapFilter.NONE,
        slice_wh=(640, 640),
    )

    for frame in frame_generator:
        detections = slicer(frame).with_nms(threshold=0.1)
        detections = ball_tracker.update(detections)
        annotated_frame = frame.copy()
        annotated_frame = ball_annotator.annotate(annotated_frame, detections)
        yield annotated_frame


def run_player_tracking(
    source_video_path: str,
    device: str,
    player_imgsz: int
) -> Iterator[np.ndarray]:
    """
    Run player tracking on a video and yield annotated frames with tracked players.

    Args:
        source_video_path (str): Path to the source video.
        device (str): Device to run the model on (e.g., 'cpu', 'cuda').

    Yields:
        Iterator[np.ndarray]: Iterator over annotated frames.
    """
    player_detection_model = YOLO(PLAYER_DETECTION_MODEL_PATH).to(device=device)
    frame_generator = sv.get_video_frames_generator(source_path=source_video_path)
    tracker = sv.ByteTrack(minimum_consecutive_frames=3)
    for frame in frame_generator:
        result = player_detection_model(frame, imgsz=player_imgsz, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(result)
        human_mask = np.isin(detections.class_id, [PLAYER_CLASS_ID, GOALKEEPER_CLASS_ID, REFEREE_CLASS_ID])
        detections = detections[human_mask]
        detections = tracker.update_with_detections(detections)

        labels = format_labels(detections)

        annotated_frame = frame.copy()
        annotated_frame = ELLIPSE_ANNOTATOR.annotate(annotated_frame, detections)
        annotated_frame = ELLIPSE_LABEL_ANNOTATOR.annotate(
            annotated_frame, detections, labels=labels)
        yield annotated_frame


def run_team_classification(
    source_video_path: str,
    device: str,
    player_imgsz: int,
    max_crops: int,
    csv_writer: Optional[csv.writer] = None
) -> Iterator[np.ndarray]:
    """
    Run team classification on a video and yield annotated frames with team colors.

    Args:
        source_video_path (str): Path to the source video.
        device (str): Device to run the model on (e.g., 'cpu', 'cuda').

    Yields:
        Iterator[np.ndarray]: Iterator over annotated frames.
    """
    player_detection_model = YOLO(PLAYER_DETECTION_MODEL_PATH).to(device=device)
    frame_generator = sv.get_video_frames_generator(
        source_path=source_video_path, stride=STRIDE)

    crops = []
    for frame in tqdm(frame_generator, desc='collecting crops'):
        result = player_detection_model(frame, imgsz=player_imgsz, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(result)
        fit_players = filter_detections_for_team_fit(
            detections[detections.class_id == PLAYER_CLASS_ID]
        )
        crops.extend(get_crops(frame, fit_players))
        if len(crops) >= max_crops:
            crops = crops[:max_crops]
            break

    team_classifier = TeamClassifier(device=device)
    classifier_ready = len(crops) > 0
    if classifier_ready:
        team_classifier.fit(crops)

    frame_generator = sv.get_video_frames_generator(source_path=source_video_path)
    tracker = sv.ByteTrack(minimum_consecutive_frames=3)
    team_smoother = TeamSmoother()
    for frame_idx, frame in enumerate(frame_generator):
        result = player_detection_model(frame, imgsz=player_imgsz, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(result)
        detections = tracker.update_with_detections(detections)

        players = detections[detections.class_id == PLAYER_CLASS_ID]
        crops = get_crops(frame, players)
        raw_players_team_id = (
            team_classifier.predict(crops) if classifier_ready else np.zeros(len(players), dtype=int)
        )
        players_team_id = team_smoother.smooth(players.tracker_id, raw_players_team_id)

        goalkeepers = detections[detections.class_id == GOALKEEPER_CLASS_ID]
        raw_goalkeepers_team_id = resolve_goalkeepers_team_id(
            players, players_team_id, goalkeepers)
        goalkeepers_team_id = team_smoother.smooth(goalkeepers.tracker_id, raw_goalkeepers_team_id)

        referees = detections[detections.class_id == REFEREE_CLASS_ID]
        balls = select_most_confident_ball(detections[detections.class_id == BALL_CLASS_ID])

        detections = sv.Detections.merge([players, goalkeepers, balls, referees])
        color_lookup = np.array(
                players_team_id.tolist() +
                goalkeepers_team_id.tolist() +
                [2] * len(balls) +
                [REFEREE_CLASS_ID] * len(referees)
        )
        team_lookup_for_labels = np.array(
            players_team_id.tolist() +
            goalkeepers_team_id.tolist() +
            [-1] * len(balls) +
            [-1] * len(referees)
        )
        labels = format_labels(detections, team_lookup_for_labels)
        possession_team, owner_tracker_id = estimate_possession(players, players_team_id, balls)

        annotated_frame = frame.copy()
        annotated_frame = ELLIPSE_ANNOTATOR.annotate(
            annotated_frame, detections, custom_color_lookup=color_lookup)
        annotated_frame = TRIANGLE_ANNOTATOR.annotate(annotated_frame, balls)
        annotated_frame = ELLIPSE_LABEL_ANNOTATOR.annotate(
            annotated_frame, detections, labels, custom_color_lookup=color_lookup)
        annotated_frame = draw_stats_panel(
            annotated_frame,
            team0_count=int(np.sum(players_team_id == 0)),
            team1_count=int(np.sum(players_team_id == 1)),
            goalkeeper_count=len(goalkeepers),
            referee_count=len(referees),
            ball_detected=len(balls) > 0,
            possession_team=possession_team,
            owner_tracker_id=owner_tracker_id
        )
        if csv_writer is not None:
            write_frame_csv_rows(
                writer=csv_writer,
                frame_idx=frame_idx,
                detections=detections,
                team_lookup=team_lookup_for_labels,
                possession_team=possession_team,
                owner_tracker_id=owner_tracker_id
            )
        yield annotated_frame


def run_radar(
    source_video_path: str,
    device: str,
    player_imgsz: int,
    max_crops: int,
    csv_writer: Optional[csv.writer] = None
) -> Iterator[np.ndarray]:
    player_detection_model = YOLO(PLAYER_DETECTION_MODEL_PATH).to(device=device)
    pitch_detection_model = YOLO(PITCH_DETECTION_MODEL_PATH).to(device=device)
    frame_generator = sv.get_video_frames_generator(
        source_path=source_video_path, stride=STRIDE)

    crops = []
    for frame in tqdm(frame_generator, desc='collecting crops'):
        result = player_detection_model(frame, imgsz=player_imgsz, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(result)
        fit_players = filter_detections_for_team_fit(
            detections[detections.class_id == PLAYER_CLASS_ID]
        )
        crops.extend(get_crops(frame, fit_players))
        if len(crops) >= max_crops:
            crops = crops[:max_crops]
            break

    team_classifier = TeamClassifier(device=device)
    classifier_ready = len(crops) > 0
    if classifier_ready:
        team_classifier.fit(crops)

    frame_generator = sv.get_video_frames_generator(source_path=source_video_path)
    tracker = sv.ByteTrack(minimum_consecutive_frames=3)
    team_smoother = TeamSmoother()
    last_transformer: Optional[ViewTransformer] = None
    for frame_idx, frame in enumerate(frame_generator):
        result = pitch_detection_model(frame, verbose=False)[0]
        keypoints = sv.KeyPoints.from_ultralytics(result)
        result = player_detection_model(frame, imgsz=player_imgsz, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(result)
        detections = tracker.update_with_detections(detections)

        players = detections[detections.class_id == PLAYER_CLASS_ID]
        crops = get_crops(frame, players)
        raw_players_team_id = (
            team_classifier.predict(crops) if classifier_ready else np.zeros(len(players), dtype=int)
        )
        players_team_id = team_smoother.smooth(players.tracker_id, raw_players_team_id)

        goalkeepers = detections[detections.class_id == GOALKEEPER_CLASS_ID]
        raw_goalkeepers_team_id = resolve_goalkeepers_team_id(
            players, players_team_id, goalkeepers)
        goalkeepers_team_id = team_smoother.smooth(goalkeepers.tracker_id, raw_goalkeepers_team_id)

        referees = detections[detections.class_id == REFEREE_CLASS_ID]
        balls = select_most_confident_ball(detections[detections.class_id == BALL_CLASS_ID])

        detections = sv.Detections.merge([players, goalkeepers, balls, referees])
        color_lookup = np.array(
            players_team_id.tolist() +
            goalkeepers_team_id.tolist() +
            [2] * len(balls) +
            [REFEREE_CLASS_ID] * len(referees)
        )
        team_lookup_for_labels = np.array(
            players_team_id.tolist() +
            goalkeepers_team_id.tolist() +
            [-1] * len(balls) +
            [-1] * len(referees)
        )
        labels = format_labels(detections, team_lookup_for_labels)
        possession_team, owner_tracker_id = estimate_possession(players, players_team_id, balls)

        annotated_frame = frame.copy()
        annotated_frame = ELLIPSE_ANNOTATOR.annotate(
            annotated_frame, detections, custom_color_lookup=color_lookup)
        annotated_frame = TRIANGLE_ANNOTATOR.annotate(annotated_frame, balls)
        annotated_frame = ELLIPSE_LABEL_ANNOTATOR.annotate(
            annotated_frame, detections, labels,
            custom_color_lookup=color_lookup)
        valid_pitch_keypoints = int(np.sum((keypoints.xy[0][:, 0] > 1) & (keypoints.xy[0][:, 1] > 1)))
        annotated_frame = draw_stats_panel(
            annotated_frame,
            team0_count=int(np.sum(players_team_id == 0)),
            team1_count=int(np.sum(players_team_id == 1)),
            goalkeeper_count=len(goalkeepers),
            referee_count=len(referees),
            ball_detected=len(balls) > 0,
            possession_team=possession_team,
            owner_tracker_id=owner_tracker_id,
            valid_pitch_keypoints=valid_pitch_keypoints
        )

        h, w, _ = frame.shape
        radar, last_transformer, valid_pitch_keypoints = render_radar(
            detections, keypoints, color_lookup, last_transformer
        )
        pitch_points = None
        if radar is not None and last_transformer is not None:
            try:
                pitch_points = last_transformer.transform_points(
                    detections.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
                )
            except ValueError:
                pitch_points = None
        if radar is not None:
            radar = sv.resize_image(radar, (w // 2, h // 2))
            radar_h, radar_w, _ = radar.shape
            rect = sv.Rect(
                x=w // 2 - radar_w // 2,
                y=h - radar_h,
                width=radar_w,
                height=radar_h
            )
            annotated_frame = sv.draw_image(annotated_frame, radar, opacity=0.5, rect=rect)
        else:
            cv2.putText(
                annotated_frame,
                "Radar unavailable",
                (w // 2 - 100, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )
        if csv_writer is not None:
            write_frame_csv_rows(
                writer=csv_writer,
                frame_idx=frame_idx,
                detections=detections,
                team_lookup=team_lookup_for_labels,
                possession_team=possession_team,
                owner_tracker_id=owner_tracker_id,
                pitch_points=pitch_points
            )
        yield annotated_frame


def main(
    source_video_path: str,
    target_video_path: str,
    device: str,
    mode: Mode,
    player_imgsz: int,
    max_crops: int,
    display: bool,
    export_csv_path: Optional[str] = None
) -> None:
    csv_file: Optional[TextIO] = None
    csv_writer: Optional[csv.writer] = None
    if export_csv_path:
        csv_file = open(export_csv_path, 'w', newline='', encoding='utf-8')
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow([
            'frame_idx', 'class_id', 'tracker_id', 'team_id',
            'image_x', 'image_y', 'pitch_x', 'pitch_y',
            'possession_team', 'owner_tracker_id'
        ])

    if mode == Mode.PITCH_DETECTION:
        frame_generator = run_pitch_detection(
            source_video_path=source_video_path, device=device)
    elif mode == Mode.PLAYER_DETECTION:
        frame_generator = run_player_detection(
            source_video_path=source_video_path, device=device, player_imgsz=player_imgsz)
    elif mode == Mode.BALL_DETECTION:
        frame_generator = run_ball_detection(
            source_video_path=source_video_path, device=device)
    elif mode == Mode.PLAYER_TRACKING:
        frame_generator = run_player_tracking(
            source_video_path=source_video_path, device=device, player_imgsz=player_imgsz)
    elif mode == Mode.TEAM_CLASSIFICATION:
        frame_generator = run_team_classification(
            source_video_path=source_video_path, device=device,
            player_imgsz=player_imgsz, max_crops=max_crops, csv_writer=csv_writer)
    elif mode == Mode.RADAR:
        frame_generator = run_radar(
            source_video_path=source_video_path, device=device,
            player_imgsz=player_imgsz, max_crops=max_crops, csv_writer=csv_writer)
    else:
        raise NotImplementedError(f"Mode {mode} is not implemented.")

    video_info = sv.VideoInfo.from_video_path(source_video_path)
    try:
        with sv.VideoSink(target_video_path, video_info) as sink:
            for frame in frame_generator:
                sink.write_frame(frame)

                if display:
                    cv2.imshow("frame", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
            if display:
                cv2.destroyAllWindows()
    finally:
        if csv_file is not None:
            csv_file.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='')
    parser.add_argument('--source_video_path', type=str, required=True)
    parser.add_argument('--target_video_path', type=str, required=True)
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--player_imgsz', type=int, default=DEFAULT_PLAYER_IMGSZ)
    parser.add_argument('--max_crops', type=int, default=DEFAULT_MAX_CROPS)
    parser.add_argument('--no-display', action='store_true')
    parser.add_argument('--export_csv_path', type=str, default=None)
    parser.add_argument('--mode', type=Mode, default=Mode.PLAYER_DETECTION)
    args = parser.parse_args()
    main(
        source_video_path=args.source_video_path,
        target_video_path=args.target_video_path,
        device=args.device,
        mode=args.mode,
        player_imgsz=args.player_imgsz,
        max_crops=args.max_crops,
        display=not args.no_display,
        export_csv_path=args.export_csv_path
    )
