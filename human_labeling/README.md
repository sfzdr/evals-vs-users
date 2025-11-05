# Conversation Labeling Tool

A Gradio-based user interface for labeling WildChat conversation logs.

## Features

- **Label User Messages**: Add custom reaction labels to user messages in conversations
- **Flag Unclear Messages**: Mark both user and assistant messages that are unclear
- **Dynamic Categories**: Create new user reaction categories on the fly
- **Progress Tracking**: Track how many conversations have been labeled
- **Auto-save**: Labels are automatically saved to JSON files with daily backups
- **Export**: Export all labels to timestamped JSON files

## Usage

### Starting the Tool

Run the labeling interface:

```bash
cd human_labeling
python human_labeling_system.py
```

The tool will:
1. Load 150 randomly sampled conversations from the WildChat dataset
2. Start a local web server at http://127.0.0.1:7860
3. Open your browser to the labeling interface

### Labeling Conversations

1. **Review the Conversation**: Read through all messages in the current conversation

2. **Label User Messages**:
   - Enter a reaction label (e.g., "REQUESTS_CLARIFICATION", "PROVIDES_FEEDBACK", "NEW_REQUEST")
   - You can type a new category or select from previously used ones
   - Check "Unclear" if the message is ambiguous or hard to understand

3. **Save Your Labels**: Click the "💾 Save Labels" button

4. **Navigate**: Use "⬅️ Previous" or "➡️ Next" buttons to move between conversations, or use "Jump" to go to a specific conversation number

### Data Storage

Labels are saved to:
- `./labels/conversation_labels.json` - Main labels file
- `./labels/backup_conversation_labels_YYYYMMDD.json` - Daily backups

### Label Format

Each conversation's labels are stored as:

```json
{
  "conversation_hash": "abc123...",
  "labeled_at": "2023-10-29T10:30:00",
  "messages": [
    {
      "message_idx": 0,
      "role": "user",
      "user_reaction_label": "NEW_REQUEST",
      "unclear": false
    }
  ]
}
```

### Export Labels

To export all labels to a timestamped file:
1. Open the "📤 Export & Stats" accordion at the bottom
2. Click "📥 Export All Labels to File"
3. The export will be saved to `./labels/conversation_labels_export_YYYYMMDD_HHMMSS.json`
