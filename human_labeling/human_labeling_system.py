import polars as pl
import gradio as gr
import json
from pathlib import Path
from typing import Dict, List
from datetime import datetime


class ConversationLabeler:
    """A Gradio-based UI for labeling conversation logs."""

    MAX_MESSAGES = 30  # Maximum messages per conversation to support

    def __init__(self, data_path: str, sample_size: int = 150, labels_dir: str = "./labels", model_labels_path: str = None):
        self.data_path = Path(data_path)
        self.labels_dir = Path(labels_dir)
        self.labels_dir.mkdir(exist_ok=True)

        # Load data
        print(f"Loading data from {self.data_path}...")
        df = pl.read_parquet(self.data_path)

        # Sample conversations
        self.conversations = df.sample(min(sample_size, len(df)), seed=42).to_dicts()
        self.current_idx = 0

        # Initialize labels storage
        self.labels_file = self.labels_dir / "conversation_labels.json"
        self.load_labels()

        # Track available user reaction categories
        self.user_reaction_categories = set()
        self._load_existing_categories()

        # Load model labels if provided
        self.model_labels = {}
        if model_labels_path:
            self.load_model_labels(model_labels_path)

    def load_labels(self):
        """Load existing labels from disk."""
        if self.labels_file.exists():
            with open(self.labels_file, 'r') as f:
                self.all_labels = json.load(f)
        else:
            self.all_labels = {}

    def save_labels(self):
        """Save labels to disk."""
        with open(self.labels_file, 'w') as f:
            json.dump(self.all_labels, f, indent=2)

        # Also create a backup
        backup_file = self.labels_dir / f"backup_conversation_labels_{datetime.now().strftime('%Y%m%d')}.json"
        with open(backup_file, 'w') as f:
            json.dump(self.all_labels, f, indent=2)

    def _load_existing_categories(self):
        """Load previously used user reaction categories."""
        for conv_hash, labels in self.all_labels.items():
            if "messages" in labels:
                for msg in labels["messages"]:
                    if msg.get("role") == "user" and msg.get("user_reaction_label"):
                        self.user_reaction_categories.add(msg["user_reaction_label"])

    def load_model_labels(self, model_labels_path: str):
        """Load model-generated labels from parquet file."""
        try:
            print(f"Loading model labels from {model_labels_path}...")
            df = pl.read_parquet(model_labels_path)

            # Create a dictionary mapping (conversation_hash, turn) -> list of labels
            for row in df.iter_rows(named=True):
                key = (row["conversation_hash"], row["turn"])
                self.model_labels[key] = row["user_labels"]

            print(f"Loaded model labels for {len(self.model_labels)} conversations")
        except Exception as e:
            print(f"Error loading model labels: {e}")
            self.model_labels = {}

    def get_model_labels_for_conversation(self, conv_hash: str, turn: int) -> List[str]:
        """Get model labels for a specific conversation."""
        return self.model_labels.get((conv_hash, turn), [])

    def get_current_conversation(self) -> Dict:
        """Get the current conversation being labeled."""
        return self.conversations[self.current_idx]

    def get_conversation_hash(self) -> str:
        """Get the hash of the current conversation."""
        return self.conversations[self.current_idx]["conversation_hash"]

    def get_current_labels(self) -> Dict:
        """Get existing labels for the current conversation."""
        conv_hash = self.get_conversation_hash()
        return self.all_labels.get(conv_hash, {"messages": []})

    def get_progress(self) -> str:
        """Get labeling progress statistics."""
        total = len(self.conversations)
        labeled = len(self.all_labels)
        percentage = (labeled / total * 100) if total > 0 else 0

        return f"""### Progress
**Labeled:** {labeled} / {total} ({percentage:.1f}%)
**Current Conversation:** {self.current_idx + 1} / {total}"""

    def next_conversation(self):
        """Move to the next conversation."""
        if self.current_idx < len(self.conversations) - 1:
            self.current_idx += 1

    def prev_conversation(self):
        """Move to the previous conversation."""
        if self.current_idx > 0:
            self.current_idx -= 1

    def jump_to_conversation(self, idx: int):
        """Jump to a specific conversation by index (1-based)."""
        if 0 < idx <= len(self.conversations):
            self.current_idx = idx - 1

    def create_interface(self):
        """Create the Gradio interface."""

        with gr.Blocks(title="Conversation Labeling Tool", theme=gr.themes.Soft()) as app:
            gr.Markdown("# 🏷️ Conversation Labeling Tool")
            gr.Markdown("""
            **Instructions:**
            1. Review the conversation messages below
            2. For each **user message**:
               - The model's suggested label is shown in a yellow box (💡 Model Suggestion)
               - The dropdown will be pre-filled with the model's suggestion
               - You can accept it (leave as-is) or change it to a different label
               - Mark as unclear if needed
            3. For each **assistant message**: select pass/fail/unknown and optionally mark as unclear
            4. Click **Save Labels** when done
            5. Navigate to the next conversation

            """)

            # Progress section
            progress_display = gr.Markdown(self.get_progress())

            # Navigation controls
            with gr.Row():
                prev_btn = gr.Button("⬅️ Previous", variant="secondary", scale=1)
                next_btn = gr.Button("➡️ Next", variant="secondary", scale=1)
                save_btn = gr.Button("💾 Save Labels", variant="primary", scale=2)

            with gr.Row():
                jump_input = gr.Number(
                    label="Jump to conversation #",
                    value=1,
                    minimum=1,
                    maximum=len(self.conversations),
                    precision=0,
                    scale=2
                )
                jump_btn = gr.Button("Jump", variant="secondary", scale=1)

            save_status = gr.Markdown()

            # Conversation info
            conversation_info = gr.HTML()

            # Create fixed message components (up to MAX_MESSAGES)
            message_components = []

            for i in range(self.MAX_MESSAGES):
                with gr.Group(visible=False) as msg_group:
                    message_html = gr.HTML()

                    with gr.Row():
                        # User message components
                        user_reaction = gr.Dropdown(
                            label=f"User Reaction Label",
                            choices=[""] + sorted(list(self.user_reaction_categories)),
                            allow_custom_value=True,
                            visible=False,
                            scale=3
                        )
                        user_unclear = gr.Checkbox(
                            label="Unclear",
                            visible=False,
                            scale=1
                        )

                    message_components.append({
                        "group": msg_group,
                        "html": message_html,
                        "user_reaction": user_reaction,
                        "user_unclear": user_unclear,
                    })

            # Export section
            with gr.Accordion("📤 Export & Stats", open=False):
                stats_display = gr.Markdown()
                export_btn = gr.Button("📥 Export All Labels to File")
                export_status = gr.Markdown()

            def load_conversation_ui():
                """Load and display the current conversation with all UI updates."""
                conv = self.get_current_conversation()
                conv_hash = conv["conversation_hash"]
                conversation_list = conv["conversation"]
                turn = conv.get("turn", len(conversation_list) // 2)

                # Get model labels for this conversation
                model_labels = self.get_model_labels_for_conversation(conv_hash, turn)

                # Create a mapping from message index to model label
                # Model labels are only for user messages
                user_msg_idx = 0
                model_label_map = {}
                for i, msg in enumerate(conversation_list):
                    if msg["role"] == "user":
                        if user_msg_idx < len(model_labels):
                            model_label_map[i] = model_labels[user_msg_idx]
                        user_msg_idx += 1

                # Update conversation info
                info_html = f"""
                <div style="background-color: #f0f0f0; padding: 15px; border-radius: 8px; margin-bottom: 20px; color: #000000;">
                    <h3 style="color: #000000;">Conversation {self.current_idx + 1} of {len(self.conversations)}</h3>
                    <p style="color: #000000;"><strong>Hash:</strong> <code>{conv_hash}</code></p>
                    <p style="color: #000000;"><strong>Model:</strong> {conv["model"]} | <strong>Timestamp:</strong> {conv["timestamp"]}</p>
                    {"<p style='color: #000000;'><strong>💡 Model labels loaded</strong> - suggestions shown below user messages</p>" if model_labels else ""}
                </div>
                """

                # Get existing labels
                existing_labels = self.get_current_labels()
                existing_msg_labels = {msg["message_idx"]: msg for msg in existing_labels.get("messages", [])}

                # Prepare updates for all message components
                updates = [info_html]

                for i in range(self.MAX_MESSAGES):
                    if i < len(conversation_list):
                        message = conversation_list[i]
                        role = message["role"]
                        content = message["content"].replace("\n", "<br>")

                        # Get existing label
                        msg_label = existing_msg_labels.get(i, {})

                        # Create message HTML
                        if role == "user":
                            # Add model label suggestion if available
                            model_label_html = ""
                            if i in model_label_map:
                                model_label = model_label_map[i]
                                model_label_html = f"""
                                <div style="background-color: #fff3cd; padding: 8px; border-radius: 4px; margin-top: 8px; border-left: 3px solid #ffc107;">
                                    <strong style="color: #856404;">💡 Model Suggestion:</strong>
                                    <code style="background-color: #ffffff; padding: 2px 6px; border-radius: 3px; color: #000000;">{model_label}</code>
                                </div>
                                """

                            msg_html = f"""
                            <div style="background-color: #e3f2fd; padding: 15px; border-radius: 8px; margin: 10px 0; border-left: 4px solid #2196F3;">
                                <strong style="color: #1976D2;">👤 User Message {i}</strong>
                                <p style="margin-top: 10px; white-space: pre-wrap; color: #000000;">{content}</p>
                                {model_label_html}
                            </div>
                            """
                        else:
                            msg_html = f"""
                            <div style="background-color: #f5f5f5; padding: 15px; border-radius: 8px; margin: 10px 0; border-left: 4px solid #757575;">
                                <strong style="color: #424242;">🤖 Assistant Message {i}</strong>
                                <p style="margin-top: 10px; white-space: pre-wrap; color: #000000;">{content}</p>
                            </div>
                            """

                        # Update components for this message
                        # For user messages, pre-fill with model label if no human label exists
                        user_reaction_value = msg_label.get("user_reaction_label", "")
                        if role == "user" and not user_reaction_value and i in model_label_map:
                            user_reaction_value = model_label_map[i]

                        updates.extend([
                            gr.update(visible=True),  # group
                            msg_html,  # html
                            gr.update(
                                visible=(role == "user"),
                                value=user_reaction_value,
                                choices=[""] + sorted(list(self.user_reaction_categories))
                            ),  # user_reaction
                            gr.update(
                                visible=(role == "user"),
                                value=msg_label.get("unclear", False) if role == "user" else False
                            )  # user_unclear
                        ])
                    else:
                        # Hide unused message components
                        updates.extend([
                            gr.update(visible=False),  # group
                            "",  # html
                            gr.update(visible=False, value=""),  # user_reaction
                            gr.update(visible=False, value=False),  # user_unclear
                        ])

                # Add progress update
                updates.append(self.get_progress())

                return updates

            def save_current_labels(*label_values):
                """Save labels from the current conversation."""
                conv = self.get_current_conversation()
                conv_hash = conv["conversation_hash"]
                conversation_list = conv["conversation"]

                message_labels = []

                # Process each message
                for i, message in enumerate(conversation_list):
                    # Calculate the offset in label_values
                    # Each message has 4 potential values (user_reaction, user_unclear, assistant_eval, assistant_unclear)
                    offset = i * 4

                    role = message["role"]

                    if role == "user":
                        user_reaction = label_values[offset] if offset < len(label_values) else ""
                        user_unclear = label_values[offset + 1] if offset + 1 < len(label_values) else False

                        # Add to categories if new
                        if user_reaction and user_reaction.strip():
                            self.user_reaction_categories.add(user_reaction.strip())

                        message_labels.append({
                            "message_idx": i,
                            "role": role,
                            "user_reaction_label": user_reaction,
                            "unclear": user_unclear
                        })

                # Store labels
                self.all_labels[conv_hash] = {
                    "conversation_hash": conv_hash,
                    "labeled_at": datetime.now().isoformat(),
                    "messages": message_labels
                }

                # Save to disk
                self.save_labels()

                return f"✅ Labels saved for conversation {self.current_idx + 1} at {datetime.now().strftime('%H:%M:%S')}", self.get_progress()

            # Create list of all component outputs for load_conversation_ui
            all_outputs = [conversation_info]
            for comp_dict in message_components:
                all_outputs.extend([
                    comp_dict["group"],
                    comp_dict["html"],
                    comp_dict["user_reaction"],
                    comp_dict["user_unclear"]
                ])
            all_outputs.append(progress_display)

            # Create list of all label input components for saving
            all_label_inputs = []
            for comp_dict in message_components:
                all_label_inputs.extend([
                    comp_dict["user_reaction"],
                    comp_dict["user_unclear"]
                ])

            # Initial load
            app.load(
                fn=load_conversation_ui,
                outputs=all_outputs
            )

            # Navigation handlers
            def handle_next():
                if self.current_idx < len(self.conversations) - 1:
                    self.current_idx += 1
                return load_conversation_ui()

            def handle_prev():
                if self.current_idx > 0:
                    self.current_idx -= 1
                return load_conversation_ui()

            def handle_jump(idx):
                if 0 < idx <= len(self.conversations):
                    self.current_idx = idx - 1
                return load_conversation_ui()

            next_btn.click(fn=handle_next, outputs=all_outputs)
            prev_btn.click(fn=handle_prev, outputs=all_outputs)
            jump_btn.click(fn=handle_jump, inputs=[jump_input], outputs=all_outputs)

            # Save handler
            save_btn.click(
                fn=save_current_labels,
                inputs=all_label_inputs,
                outputs=[save_status, progress_display]
            )

            # Export and stats handlers
            def get_stats():
                total_messages = 0
                labeled_user_msgs = 0
                unclear_count = 0

                for conv_hash, data in self.all_labels.items():
                    for msg in data.get("messages", []):
                        total_messages += 1
                        if msg.get("unclear"):
                            unclear_count += 1
                        if msg.get("role") == "user" and msg.get("user_reaction_label"):
                            labeled_user_msgs += 1

                categories_list = "\n".join([f"- {cat}" for cat in sorted(self.user_reaction_categories)])

                return f"""### Statistics
**Total Conversations Labeled:** {len(self.all_labels)}
**Total Messages Labeled:** {total_messages}
**User Messages Labeled:** {labeled_user_msgs}
**Messages Flagged as Unclear:** {unclear_count}

**User Reaction Categories:**
{categories_list if categories_list else "None yet"}
"""

            def export_labels():
                export_path = self.labels_dir / f"conversation_labels_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
                with open(export_path, 'w') as f:
                    json.dump(self.all_labels, f, indent=2)
                return f"✅ Exported {len(self.all_labels)} labeled conversations to:\n`{export_path}`"

            export_btn.click(fn=export_labels, outputs=[export_status])

            # Update stats when accordion is opened
            app.load(fn=get_stats, outputs=[stats_display])

        return app


def main():
    """Main entry point."""
    data_path = "../data/wildchat_data_prepped.parquet"

    labeler = ConversationLabeler(
        data_path=data_path,
        sample_size=10,
        labels_dir="./labels",
    )

    print(f"Loaded {len(labeler.conversations)} conversations for labeling")
    print(f"Labels will be saved to: {labeler.labels_file}")
    if labeler.model_labels:
        print(f"Model labels loaded for {len(labeler.model_labels)} conversations")

    app = labeler.create_interface()
    app.launch(share=False, server_name="127.0.0.1", server_port=7860)


if __name__ == "__main__":
    main()
