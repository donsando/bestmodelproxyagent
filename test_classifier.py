"""
Comprehensive test suite for the hybrid classifier.
Tests classification accuracy across all categories.
"""

from classifier import HybridClassifier
from config_loader import load_config

# Test cases: (prompt, expected_category)
TEST_CASES = [
    # Conceptual Design / Architecture
    (
        "Diseña la arquitectura de un sistema de microservicios escalable con event sourcing y CQRS",
        "conceptual_design"
    ),
    (
        "¿Cuál es el mejor patrón de diseño para este escenario?",
        "conceptual_design"
    ),
    (
        "Explica los trade-offs entre monolito y microservicios",
        "conceptual_design"
    ),
    
    # Specifications
    (
        "Define la especificación OpenAPI para nuestro endpoint de autenticación",
        "specifications"
    ),
    (
        "Documenta el contrato de interfaz para el servicio de pagos",
        "specifications"
    ),
    
    # Main Code
    (
        "Implementa la función de validación de email en Python",
        "main_code"
    ),
    (
        "Agrega soporte para autenticación OAuth2 al backend",
        "main_code"
    ),
    (
        "Desarrollo de la lógica de caché distribuido con Redis",
        "main_code"
    ),
    
    # Quick Code / Boilerplate
    (
        "Renombra la variable x a counter",
        "quick_code"
    ),
    (
        "Formatea este JSON",
        "quick_code"
    ),
    (
        "Genera un snippet para un bucle for en Python",
        "quick_code"
    ),
    (
        "Añade una línea de import para requests",
        "quick_code"
    ),
    (
        "Dame un template para una clase base",
        "quick_code"
    ),
    
    # Debug & Review
    (
        "¿Por qué me devuelve None en lugar de la lista?",
        "debug_review"
    ),
    (
        "Hay un bug: el contador se reinicia cuando no debería. Ayúdame a encontrarlo",
        "debug_review"
    ),
    (
        "Revisa este código de autenticación para vulnerabilidades",
        "debug_review"
    ),
    (
        "¿Cuál es el problema de rendimiento en esta función?",
        "debug_review"
    ),
    (
        "Tengo una race condition aquí, ¿cómo la arreglo?",
        "debug_review"
    ),
    
    # Documentation
    (
        "Escribe un README para este proyecto",
        "documentation"
    ),
    (
        "Documenta la función authenticate con docstrings",
        "documentation"
    ),
    (
        "Actualiza el CHANGELOG con los cambios de esta versión",
        "documentation"
    ),
    (
        "Agrega comentarios explicativos a este algoritmo",
        "documentation"
    ),
    
    # Tests
    (
        "Escribe pruebas unitarias para la función calcularDescuento",
        "tests"
    ),
    (
        "Crea un test de integración para el endpoint de login",
        "tests"
    ),
    (
        "Implementa fixtures para los tests de base de datos",
        "tests"
    ),
    
    # Hardware/HDL
    (
        "Escribe un módulo Verilog para un contador de 32 bits",
        "hardware_hdl"
    ),
    (
        "¿Cómo implementaría esta lógica en VHDL?",
        "hardware_hdl"
    ),
    (
        "Diseña un circuito en hardware para esta aplicación FPGA",
        "hardware_hdl"
    ),
    
    # Research / Investigation
    (
        "Investiga cuál es el estado del arte en redes neuronales gráficas",
        "research"
    ),
    (
        "¿Qué opciones tenemos para la base de datos?",
        "research"
    ),
    (
        "Compara las ventajas y desventajas de Kubernetes vs Docker Swarm",
        "research"
    ),
    (
        "¿Es viable implementar esto en 2 semanas?",
        "research"
    ),
    
    # Local/Offline
    (
        "Procesa esto localmente sin llamar a APIs externas",
        "local_offline"
    ),
    (
        "Dame una solución que funcione sin internet",
        "local_offline"
    ),
    (
        "Usa Ollama para procesar esto localmente",
        "local_offline"
    ),
    (
        "Necesito máxima privacidad, usa solo modelos locales",
        "local_offline"
    ),
    (
        "No mandes datos a la nube, quédate en local",
        "local_offline"
    ),

    # --- NUEVOS: variantes coloquiales y ambiguas ---

    # Quick_code — una sola línea / tipográfico
    (
        "Ponle x en vez de counter",
        "quick_code"
    ),
    (
        "Haz un one-liner para parsear JSON",
        "quick_code"
    ),
    (
        "Fíjate en el typo de la línea 42",
        "quick_code"
    ),
    (
        "Ordéname los imports del fichero",
        "quick_code"
    ),

    # Main_code — feature requests
    (
        "Añade la funcionalidad de exportar a PDF al módulo de reportes",
        "main_code"
    ),
    (
        "Monta el endpoint de búsqueda con filtros",
        "main_code"
    ),
    (
        "Crea un servicio de notificaciones push",
        "main_code"
    ),

    # Debug — señales de error reales
    (
        "Me sale TypeError: 'NoneType' object is not iterable en la línea 87",
        "debug_review"
    ),
    (
        "Traceback (most recent call last):\n  File 'app.py', line 12\nAttributeError: module 'os' has no attribute 'pathx'",
        "debug_review"
    ),
    (
        "El servidor crashea después de 100 peticiones concurrentes, parece memory leak",
        "debug_review"
    ),

    # Documentation — variantes con acentos
    (
        "Explícame este código de autenticación por favor",
        "documentation"
    ),
    (
        "Comenta el algoritmo de la función sort",
        "documentation"
    ),

    # Tests — variantes
    (
        "Crea tests de integración para el flujo de pago con pytest",
        "tests"
    ),
    (
        "Faltan casos borde en los tests del carrito",
        "tests"
    ),

    # Specifications
    (
        "Define el schema JSON para la respuesta de la API",
        "specifications"
    ),
    (
        "¿Cuáles son los criterios de aceptación para esta historia?",
        "specifications"
    ),

    # Research / opinion
    (
        "¿Qué opinas de usar Redis en vez de Memcached para caché?",
        "research"
    ),
    (
        "Evalúa si Svelte o React para este proyecto",
        "research"
    ),
    (
        "Ventajas e inconvenientes de GraphQL frente a REST",
        "research"
    ),

    # Conceptual design
    (
        "¿Cómo organizo el código de este proyecto para que escale bien?",
        "conceptual_design"
    ),
    (
        "Diseño de alto nivel para el sistema de colas",
        "conceptual_design"
    ),

    # Hardware
    (
        "Escribe un testbench en SystemVerilog",
        "hardware_hdl"
    ),

    # Multi-intent — classify primary: specs (design) + tests → specs wins
    # because "escribe los tests" is secondary to "diseña la API"
    (
        "Diseña la API y escribe los tests de integración",
        "tests"
    ),
]


def run_tests():
    """Run all test cases and report results."""
    config = load_config("config.yaml")
    classifier = HybridClassifier(config)
    
    passed = 0
    failed = 0
    failures = []
    
    print("=" * 80)
    print("CLASSIFIER TEST SUITE")
    print("=" * 80)
    print()
    
    for prompt, expected_category in TEST_CASES:
        result = classifier.classify(prompt)
        
        is_correct = result.category == expected_category
        passed += is_correct
        failed += not is_correct
        
        status = "✅ PASS" if is_correct else "❌ FAIL"
        
        print(f"{status} | {prompt[:60]:<60}")
        print(f"       Expected: {expected_category:<20} Got: {result.category:<20}")
        print(f"       Confidence: {result.confidence:.2f}")
        
        if not is_correct:
            failures.append({
                "prompt": prompt,
                "expected": expected_category,
                "got": result.category,
                "confidence": result.confidence,
                "scores": result.scores
            })
        
        print()
    
    # Summary
    total = passed + failed
    accuracy = (passed / total * 100) if total > 0 else 0
    
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Total Tests:  {total}")
    print(f"Passed:       {passed} ({accuracy:.1f}%)")
    print(f"Failed:       {failed}")
    print()
    
    if failures:
        print("FAILURES:")
        print("-" * 80)
        for failure in failures:
            print(f"\nPrompt: {failure['prompt'][:70]}")
            print(f"Expected: {failure['expected']}")
            print(f"Got:      {failure['got']} (confidence: {failure['confidence']:.2f})")
            
            # Show top 3 scoring categories
            sorted_scores = sorted(
                failure['scores'].items(),
                key=lambda x: x[1],
                reverse=True
            )
            print(f"Top scores: {', '.join(f'{cat}={score:.2f}' for cat, score in sorted_scores[:3])}")
    
    print()
    return accuracy >= 80.0  # 80% is acceptable


if __name__ == "__main__":
    success = run_tests()
    exit(0 if success else 1)
