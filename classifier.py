"""
Hybrid weighted classifier for routing prompts to appropriate model tiers.

Layer 1: Weighted regex pattern scoring
Layer 2: Structural heuristic adjustments
Layer 3: Local LLM fallback (optional, disabled by default)
"""

import re
import logging
from dataclasses import dataclass
from typing import Optional

from config_loader import FullConfig

logger = logging.getLogger(__name__)


@dataclass
class ClassificationResult:
    """Result of prompt classification."""
    category: str
    tier: int | str
    confidence: float
    scores: dict[str, float]  # All category scores
    reasoning: str


class HybridClassifier:
    """Hybrid classifier using weighted patterns and structural heuristics."""
    
    def __init__(self, config: FullConfig):
        """
        Initialize classifier with configuration.
        
        Args:
            config: FullConfig object with classification settings
        """
        self.config = config
        self.classification_config = config.classification
        self.confidence_threshold = self.classification_config.confidence_threshold
        self.default_tier = self.classification_config.default_tier
        
        # Compile patterns for efficiency
        self._compiled_patterns = self._compile_patterns()
    
    def _compile_patterns(self) -> dict[str, list[tuple[re.Pattern, float]]]:
        """
        Pre-compile all regex patterns for faster matching.
        
        Returns:
            Dict mapping category -> [(compiled_pattern, weight), ...]
        """
        compiled = {}
        
        for category_id, category_config in self.classification_config.categories.items():
            patterns_list = []
            
            # Positive patterns
            for pattern_obj in category_config.patterns:
                try:
                    compiled_pattern = re.compile(
                        pattern_obj.pattern,
                        re.IGNORECASE | re.UNICODE | re.MULTILINE
                    )
                    patterns_list.append((compiled_pattern, pattern_obj.weight))
                except re.error as e:
                    logger.warning(f"Failed to compile pattern for {category_id}: {e}")
            
            # Negative patterns (weights are negative to reduce score)
            for pattern_obj in category_config.negative_patterns:
                try:
                    compiled_pattern = re.compile(
                        pattern_obj.pattern,
                        re.IGNORECASE | re.UNICODE | re.MULTILINE
                    )
                    patterns_list.append((compiled_pattern, pattern_obj.weight))
                except re.error as e:
                    logger.warning(f"Failed to compile negative pattern for {category_id}: {e}")
            
            compiled[category_id] = patterns_list
        
        return compiled
    
    def classify(self, prompt: str) -> ClassificationResult:
        """
        Classify a prompt and return the best matching category.
        
        Args:
            prompt: The user prompt to classify
        
        Returns:
            ClassificationResult with category, tier, confidence, and reasoning
        """
        
        # Layer 1: Weighted pattern scoring (damped for ranking, raw for confidence)
        pattern_scores, raw_pattern_scores = self._score_patterns(prompt)

        # Layer 2: Structural heuristic adjustments
        heuristic_scores = self._apply_heuristics(prompt, pattern_scores)

        # Combine scores (damped, for ranking)
        final_scores = {}
        for category in pattern_scores:
            final_scores[category] = pattern_scores[category] + heuristic_scores.get(category, 0.0)

        # Raw combined score (undamped patterns + heuristics) for confidence check
        raw_final = {}
        for category in raw_pattern_scores:
            raw_final[category] = raw_pattern_scores[category] + heuristic_scores.get(category, 0.0)

        # Normalize scores to 0-1 range
        max_score = max(final_scores.values()) if final_scores else 0.0
        if max_score > 0:
            normalized_scores = {k: min(1.0, v / max_score) for k, v in final_scores.items()}
        else:
            normalized_scores = {k: 0.0 for k in final_scores}

        # Find best match
        best_category = max(normalized_scores, key=normalized_scores.get)
        best_confidence = normalized_scores[best_category]

        # Confidence check uses the RAW score of the winning category:
        # a single strong pattern (weight >= threshold) counts as confident;
        # only weak/absent evidence falls back to the default tier.
        best_raw = raw_final.get(best_category, 0.0)
        if best_raw < self.confidence_threshold:
            default_tier = self.default_tier
            # Find a category mapped to the default tier, else use main_code
            fallback_category = next(
                (cat_id for cat_id, cat_cfg in self.classification_config.categories.items()
                 if cat_cfg.tier == default_tier),
                "main_code" if "main_code" in self.classification_config.categories
                else best_category
            )
            return ClassificationResult(
                category=fallback_category,
                tier=default_tier,
                confidence=round(best_raw, 4),
                scores=normalized_scores,
                reasoning=(
                    f"Low confidence (raw score {best_raw:.2f} < threshold "
                    f"{self.confidence_threshold}), using default tier {default_tier}"
                )
            )
        
        # Get tier
        tier = self.classification_config.categories[best_category].tier
        
        # Build reasoning
        reasoning = f"Pattern match: {best_category} ({best_confidence:.2f})"
        
        return ClassificationResult(
            category=best_category,
            tier=tier,
            confidence=best_confidence,
            scores=normalized_scores,
            reasoning=reasoning
        )
    
    def _score_patterns(self, prompt: str) -> tuple[dict[str, float], dict[str, float]]:
        """
        Layer 1: Score prompt against all pattern categories.

        Args:
            prompt: User prompt

        Returns:
            Tuple of (damped_scores, raw_scores):
            - damped_scores: sqrt-damped, used for RANKING categories
            - raw_scores: undamped sums, used for CONFIDENCE threshold check
        """
        raw_scores = {}
        pattern_counts = {}

        for category_id, patterns in self._compiled_patterns.items():
            category_score = 0.0
            match_count = 0

            for compiled_pattern, weight in patterns:
                # Find all matches in the prompt
                matches = compiled_pattern.findall(prompt)
                if matches:
                    # Weight score by number of matches (diminishing returns)
                    match_count += len(matches)
                    category_score += weight * len(matches)

            raw_scores[category_id] = category_score
            pattern_counts[category_id] = match_count

        # Score normalization: divide by sqrt(pattern_count) to avoid bias
        # toward categories with many low-weight patterns
        damped_scores = dict(raw_scores)
        for category_id in damped_scores:
            count = pattern_counts[category_id]
            if count > 0:
                # Apply diminishing returns: each additional pattern match counts less
                normalization_factor = (1.0 + 0.5 * count) ** 0.5
                damped_scores[category_id] /= normalization_factor

        return damped_scores, raw_scores
    
    def _apply_heuristics(self, prompt: str, pattern_scores: dict[str, float]) -> dict[str, float]:
        """
        Layer 2: Apply structural heuristics to adjust scores.
        
        Args:
            prompt: User prompt
            pattern_scores: Current scores from Layer 1
        
        Returns:
            Dict mapping category -> heuristic adjustment
        """
        adjustments = {cat: 0.0 for cat in pattern_scores}
        heuristics = self.classification_config.heuristics or {}
        
        prompt_length = len(prompt)
        short_threshold = heuristics.get("short_prompt_threshold", 100)
        long_threshold = heuristics.get("long_prompt_threshold", 1500)
        
        # --- Length heuristics ---
        if prompt_length < short_threshold:
            # Short prompt → likely quick_code
            for cat, boost in heuristics.get("short_prompt_boost", {}).items():
                if cat in adjustments:
                    adjustments[cat] += boost
        
        if prompt_length > long_threshold:
            # Long prompt → likely complex (design, debug, etc.)
            for cat, boost in heuristics.get("long_prompt_boost", {}).items():
                if cat in adjustments:
                    adjustments[cat] += boost
        
        # --- Imperative verb heuristic ---
        imperative_verbs = r"^\s*(renam|change|fix|update|add|remov|delet|creat|generat|implement|design|build|refactor|test)"
        if re.search(imperative_verbs, prompt, re.IGNORECASE):
            boost = heuristics.get("imperative_verb_boost", 0.2)
            # Quick actions get +boost
            for cat in ["quick_code", "main_code"]:
                if cat in adjustments:
                    adjustments[cat] += boost
        
        # --- Question detection ---
        if "?" in prompt:
            for cat, boost in heuristics.get("question_boost", {}).items():
                if cat in adjustments:
                    adjustments[cat] += boost
        
        # --- Code block detection ---
        if "```" in prompt:
            for cat, boost in heuristics.get("code_block_boost", {}).items():
                if cat in adjustments:
                    adjustments[cat] += boost
        
        # --- File path detection ---
        if re.search(r"([/\\]\w+)+\.(py|js|ts|java|cpp|c|rb|go|rs)", prompt):
            for cat, boost in heuristics.get("file_path_boost", {}).items():
                if cat in adjustments:
                    adjustments[cat] += boost
        
        # --- Documentation keywords ---
        if re.search(r"\b(README|CHANGELOG|docstring)\b", prompt):
            boost = heuristics.get("doc_keyword_boost", 0.5)
            if isinstance(boost, dict):
                for cat, b in boost.items():
                    if cat in adjustments:
                        adjustments[cat] += b
            elif "documentation" in adjustments:
                adjustments["documentation"] += boost
        
        # --- Hardware keywords ---
        if re.search(r"\b(FPGA|Verilog|VHDL|HDL|hardware)\b", prompt, re.IGNORECASE):
            boost = heuristics.get("hardware_keyword_boost", 0.4)
            if isinstance(boost, dict):
                for cat, b in boost.items():
                    if cat in adjustments:
                        adjustments[cat] += b
            elif "hardware_hdl" in adjustments:
                adjustments["hardware_hdl"] += boost
        
        # --- Local/offline keywords ---
        if re.search(r"\b(local|offline|Ollama|ollama|without.*?internet|sin.*?internet)\b", prompt):
            boost = heuristics.get("local_keyword_boost", 0.8)
            if isinstance(boost, dict):
                for cat, b in boost.items():
                    if cat in adjustments:
                        adjustments[cat] += b
            elif "local_offline" in adjustments:
                adjustments["local_offline"] += boost
        
        # --- Multi-file/component detection ---
        if len(re.findall(r"\b[a-z_]\w+\.(py|js|ts|java|cpp)", prompt, re.IGNORECASE)) > 3:
            boost = heuristics.get("multi_file_boost", 0.2)
            if isinstance(boost, dict):
                for cat, b in boost.items():
                    if cat in adjustments:
                        adjustments[cat] += b
            elif "conceptual_design" in adjustments:
                adjustments["conceptual_design"] += boost

        # --- Stack trace / exception signatures ---
        if re.search(
            r"(Traceback \(most recent call last\)|Exception in thread|"
            r"at [\w.$]+\([\w.]+:\d+\)|TypeError:|AttributeError:|"
            r"NullPointerException|FATAL ERROR|panic:)",
            prompt,
            re.IGNORECASE,
        ):
            boost = heuristics.get("stack_trace_boost", 0.4)
            if isinstance(boost, dict):
                for cat, b in boost.items():
                    if cat in adjustments:
                        adjustments[cat] += b
            elif "debug_review" in adjustments:
                adjustments["debug_review"] += boost

        return adjustments

    @staticmethod
    def extract_prompt_from_messages(messages: list, max_history: int = 4) -> str:
        """
        Build classification text from chat messages.

        Prioritizes the last user message, then appends limited recent
        context (file paths, code fences, other user turns) so multi-turn
        agent requests classify better than last-message-only.
        """
        if not messages:
            return ""

        last_user = ""
        recent_bits: list[str] = []

        for msg in reversed(messages):
            role = msg.get("role", "")
            content = msg.get("content", "")
            if isinstance(content, list):
                content = " ".join(
                    part.get("text", "")
                    for part in content
                    if isinstance(part, dict) and part.get("type") == "text"
                )
            if not isinstance(content, str) or not content.strip():
                continue

            if role == "user" and not last_user:
                last_user = content
                continue

            if len(recent_bits) >= max_history:
                break

            # Keep only signal-rich context from prior turns
            if role in ("user", "system") or "```" in content or re.search(
                r"([/\\]\w+)+\.(py|js|ts|tsx|jsx|java|cpp|c|go|rs|rb)", content
            ):
                recent_bits.append(content[:500])

        if not last_user and recent_bits:
            last_user = recent_bits[0]
            recent_bits = recent_bits[1:]

        if not recent_bits:
            return last_user

        context = "\n".join(reversed(recent_bits))
        # Weight last user message higher by placing it last (patterns scan full text)
        return f"{context}\n\n{last_user}"
    
    def get_category_info(self, category_id: str) -> dict:
        """
        Get information about a category.
        
        Args:
            category_id: Category identifier
        
        Returns:
            Dict with category info (tier, description, pattern count)
        """
        if category_id not in self.classification_config.categories:
            return {}
        
        cat_config = self.classification_config.categories[category_id]
        patterns = self._compiled_patterns.get(category_id, [])
        
        return {
            "id": category_id,
            "tier": cat_config.tier,
            "description": cat_config.description,
            "pattern_count": len(patterns),
        }
    
    def list_categories(self) -> list[dict]:
        """Get list of all categories with their info."""
        return [
            self.get_category_info(cat_id)
            for cat_id in self.classification_config.categories.keys()
        ]


# Global classifier instance
_global_classifier: Optional[HybridClassifier] = None


def get_classifier(config: Optional[FullConfig] = None) -> HybridClassifier:
    """Get or create the global classifier."""
    global _global_classifier
    if _global_classifier is None:
        if config is None:
            from config_loader import load_config
            config = load_config("config.yaml")
        _global_classifier = HybridClassifier(config)
    return _global_classifier


if __name__ == "__main__":
    # Test classifier
    from config_loader import load_config
    
    config = load_config("config.yaml")
    classifier = HybridClassifier(config)
    
    test_prompts = [
        "Diseña la arquitectura de un sistema de microservicios con event sourcing",
        "Renombra la variable x a counter",
        "¿Por qué me devuelve None en vez de la lista?",
        "Escribe pruebas unitarias para la función authenticate",
        "Escribe un README para el proyecto",
    ]
    
    print("=" * 70)
    print("CLASSIFIER TEST")
    print("=" * 70)
    
    for prompt in test_prompts:
        result = classifier.classify(prompt)
        print(f"\nPrompt: {prompt[:60]}...")
        print(f"  Category: {result.category} (Tier {result.tier})")
        print(f"  Confidence: {result.confidence:.2f}")
        print(f"  Reasoning: {result.reasoning}")
    
    print("\n" + "=" * 70)
