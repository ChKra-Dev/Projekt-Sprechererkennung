import argparse
import json
from collections import defaultdict
import math

def load_json(file_path: str):
    """
    Load a JSON file and return its content.

    Args:
        file_path (str): The path to the JSON file.

    Returns:
        dict: The deserialized JSON as a Python dictionary.
    """
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Error: File not found. {file_path}")
        exit(1)
    except json.JSONDecodeError:
        print(f"Error: Invalid JSON-format in {file_path}")
        exit(1)

def get_video_duration(events):
    """
    Calculates the total duration of the video based on the latest event end time.

    Args:
        events (list): A list of event dictionaries, each with an "end_ms" key.

    Returns:
        int: The calculated duration of the video in milliseconds.
    """
    end_ms = 0
    for event in events:
        end_ms = max(end_ms, event.get("end_ms", 0))
    return end_ms

def create_timeline(events, segment_length, key_label="speaker_label"):
    """
    Creates a discretized timeline of events from a list of event segments.

    Args:
        events (list): A list of event dictionaries.
        segment_length (int): The length of each segment in milliseconds.
        key_label (str): The key in the event dictionary that contains the label
                         (e.g., "speaker_label" or "face_id").

    Returns:
        defaultdict: A timeline where keys are timestamps (in ms) and values are the labels.
    """
    timeline = defaultdict(lambda: None)
    for event in events:
        if event.get("onscreen", True):
            for t in range(event["start_ms"], event["end_ms"], segment_length):
                timeline[t] = event[key_label]
    return timeline


def map_speakers(validation_events, prediction_events, video_duration, segment_length=100):
    """
    Matches prediction face IDs to validation speaker labels based on temporal overlap.

    This function uses a greedy approach. For each known speaker label, it finds the
    unassigned predicted face ID with the maximum time overlap and assigns it.
    This process repeats until all speaker labels have been considered.

    Args:
        validation_events (list): Ground truth data with speaker labels.
        prediction_events (list): predicted data from the model with face IDs.
        video_duration (int): Total duration of the video in milliseconds.
        segment_length (int): Duration of segments for timeline comparison in ms.

    Returns:
        dict: A dictionary mapping speaker labels from validation to face IDs from prediction.
    """

    speaker_mapping = {}

    timeline_valid = create_timeline(validation_events, segment_length, "speaker_label")
    timeline_pred = create_timeline(prediction_events, segment_length, "face_id")

    # Calculate the total overlap time for each pair of validation label and prediction ID
    overlap = defaultdict(lambda: defaultdict(int))
    for t in range(0, video_duration, segment_length):
        valid_label = timeline_valid[t]
        pred_id = timeline_pred[t]

        if valid_label is not None and pred_id is not None:
            overlap[valid_label][pred_id] += segment_length

    # Greedily assign the best-matching prediction ID to each validation label
    assigned_pred_ids = set()
    for valid_label in sorted(overlap.keys()):
        best_match_id = None
        max_overlap = 0
        for pred_id, overlap_duration in overlap[valid_label].items():
            if pred_id not in assigned_pred_ids and overlap_duration > max_overlap:
                max_overlap = overlap_duration
                best_match_id = pred_id

        if best_match_id is not None:
            speaker_mapping[valid_label] = best_match_id
            assigned_pred_ids.add(best_match_id)

    return speaker_mapping


def calc_metrics(validation_events, prediction_events, speaker_mapping, video_duration, segment_length=100):
    """
    Calculates the Diarization Error Rate (DER) and other related metrics.

    The function compares the ground truth timeline with the mapped prediction timeline
    to calculate the duration of correct identification, speaker confusion, missed speech,
    and false alarms.

    Args:
        validation_events (list): Ground truth data with speaker labels.
        prediction_events (list): predicted data from the model with face IDs.
        speaker_mapping (dict): A dictionary mapping speaker labels to face IDs.
        video_duration (int): Total duration of the video in milliseconds.
        segment_length (int): Duration of segments for timeline comparison in ms.

    Returns:
        dict: A dictionary containing the DER and other calculated metrics in milliseconds.
    """

    total_valid_speech_duration = 0
    correct_duration = 0
    confusion_duration = 0
    false_alarm_duration = 0
    missed_speech_duration = 0

    timeline_valid = create_timeline(validation_events, segment_length, "speaker_label")
    timeline_pred_unmapped = create_timeline(prediction_events, segment_length, "face_id")

    for event in validation_events:
        if event.get("onscreen", True):
            total_valid_speech_duration += (event["end_ms"] - event["start_ms"])

    # Create a new timeline for predictions with mapped speaker labels
    timeline_pred_mapped = defaultdict(lambda: None)
    reverse_speaker_mapping = {v: k for k, v in speaker_mapping.items()}

    for t, face_id in timeline_pred_unmapped.items():
        if face_id is not None:
            mapped_label = reverse_speaker_mapping.get(face_id)
            if mapped_label:
                timeline_pred_mapped[t] = mapped_label
            else:
                # This is a face ID that could not be mapped to a known speaker
                timeline_pred_mapped[t] = f"Unmapped_ID_{face_id}"

    for t in range(0, video_duration, segment_length):
        valid_label = timeline_valid[t]
        pred_label = timeline_pred_mapped[t]

        if valid_label is not None and pred_label is not None:
            if valid_label == pred_label:
                correct_duration += segment_length
            else:
                confusion_duration += segment_length
        elif valid_label is not None and pred_label is None:
            missed_speech_duration += segment_length
        elif valid_label is None and pred_label is not None:
            false_alarm_duration += segment_length

    diarization_error_rate = 0.0
    if total_valid_speech_duration > 0:
        diarization_error_rate = ((confusion_duration + false_alarm_duration + missed_speech_duration)
                                  / total_valid_speech_duration)

    return {
        "total_valid_speech_duration_ms": total_valid_speech_duration,
        "correct_duration_ms": correct_duration,
        "confusion_duration_ms": confusion_duration,
        "false_alarm_duration_ms": false_alarm_duration,
        "missed_speech_duration_ms": missed_speech_duration,
        "diarization_error_rate": diarization_error_rate
    }

def main():
    """
    Main entry point for the evaluation script.

    Parses command-line arguments, loads validation and prediction data,
    runs the speaker mapping and metric calculation, and prints a final report.
    """
    parser = argparse.ArgumentParser(description="Evaluate speaker diarization")
    parser.add_argument("--validation", required=True, help="Path to the validation JSON file")
    parser.add_argument("--prediction", required=True, help="Path to the prediction JSON file")
    parser.add_argument("--segment-length", type=int, default=100, help="Segment length in milliseconds for evaluation")
    args = parser.parse_args()

    validation_data = load_json(args.validation)
    validation_events = validation_data.get("speaking_events", [])
    
    prediction_data = load_json(args.prediction)
    prediction_events = prediction_data.get("prediction_events", [])

    video_duration_valid = get_video_duration(validation_events)
    video_duration_pred = get_video_duration(prediction_events)
    video_duration = max(video_duration_valid, video_duration_pred)

    speaker_mapping = map_speakers(validation_events, prediction_events, video_duration, args.segment_length)
    print(f"Speaker Mapping: {speaker_mapping}")

    metrics = calc_metrics(validation_events, prediction_events, speaker_mapping, video_duration, args.segment_length)

    print("\n--- Evaluation Report ---")
    print(f"Video Duration:          {video_duration / 1000:.2f} seconds")
    print(f"Total Valid Speech:      {metrics['total_valid_speech_duration_ms'] / 1000:.2f} seconds")
    print(f"Correctly Identified:    {metrics['correct_duration_ms'] / 1000:.2f} seconds")
    print(f"Speaker Confusion:       {metrics['confusion_duration_ms'] / 1000:.2f} seconds")
    print(f"Missed Speech:           {metrics['missed_speech_duration_ms'] /1000:.2f} seconds")
    print(f"False Alarm:             {metrics['false_alarm_duration_ms'] /1000:.2f} seconds")
    print(f"-------------------------")
    print(f"DIARIZATION ERROR RATE: {metrics['diarization_error_rate']:.4f}")
if __name__ == "__main__":
    main()