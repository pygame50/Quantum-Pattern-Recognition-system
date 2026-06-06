from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit.visualization import plot_histogram
import numpy as np
import matplotlib.pyplot as plt

class QuantumPatternRecognizer:
    def __init__(self, num_qubits=20):
        self.num_qubits = num_qubits
        self.simulator = AerSimulator()
        
    def encode_input_pattern(self, qc, input_data):
        
        for i, value in enumerate(input_data):
            
            angle = (value * np.pi) / 2.0  
            qc.ry(angle, i)
        return qc
    
    def apply_quantum_fourier_transform(self, qc):
        
        def qft_rotations(qc, n):
            
            if n == 0:
                return
            n -= 1
            qc.h(n)
            for qubit in range(n):
                qc.cp(np.pi/2**(n-qubit), qubit, n)
            qft_rotations(qc, n)
        

        qft_rotations(qc, self.num_qubits)
        
        
        for i in range(self.num_qubits//2):
            qc.swap(i, self.num_qubits-i-1)
        
        return qc
    
    def apply_entanglement_network(self, qc):

        for i in range(self.num_qubits-1):
            qc.cx(i, i+1)
        
        
        for i in range(0, self.num_qubits-2, 2):
            qc.cx(i, i+2)
            
        
        for i in range(self.num_qubits-1):
            qc.crz(np.pi/4, i, i+1)
            
        return qc
    
    def solve_pattern_problem(self, input_data, shots=1024):
        """
        Main method: Takes input, processes through quantum circuit, returns solution
        """
        
        if len(input_data) != self.num_qubits:
            raise ValueError(f"Input must be {self.num_qubits} dimensional")
        
        
        qc = QuantumCircuit(self.num_qubits, self.num_qubits)
        
        print("Encoding input pattern into quantum states...")
        qc = self.encode_input_pattern(qc, input_data)
        
        print("Applying quantum feature extraction...")
        qc = self.apply_entanglement_network(qc)
        
        print("Performing Quantum Fourier Transform analysis...")
        qc = self.apply_quantum_fourier_transform(qc)
        
        
        for i in range(self.num_qubits):
            qc.rz(np.pi/8, i)
        

        qc.measure(range(self.num_qubits), range(self.num_qubits))
        
        print("Running quantum simulation...")
        
        transpiled_qc = transpile(qc, self.simulator, optimization_level=1)
        result = self.simulator.run(transpiled_qc, shots=shots).result()
        counts = result.get_counts()
        
        return {
            'counts': counts,
            'most_probable': max(counts, key=counts.get),
            'circuit': qc,
            'entropy': self.calculate_entropy(counts)
        }
    
    def calculate_entropy(self, counts):
        """Calculate Shannon entropy of the measurement distribution"""
        total_shots = sum(counts.values())
        probabilities = [count/total_shots for count in counts.values()]
        entropy = -sum(p * np.log2(p) for p in probabilities if p > 0)
        return entropy
    
    def visualize_results(self, results):
        """Visualize the quantum computation results"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        
        plot_histogram(results['counts'], ax=ax1)
        ax1.set_title('Quantum Measurement Results')
        
    
        labels = ['Maximum\nEntropy', 'Actual\nEntropy', 'Minimum\nEntropy']
        values = [self.num_qubits, results['entropy'], 0]
        ax2.bar(labels, values, color=['red', 'blue', 'green'])
        ax2.set_ylabel('Entropy (bits)')
        ax2.set_title('Quantum State Entropy')
        
        plt.tight_layout()
        plt.show()


def generate_complex_problem():
    
    
    np.random.seed(42)  
    sine_pattern = np.sin(np.linspace(0, 4*np.pi, 20))
    exponential_pattern = np.exp(np.linspace(-2, 2, 20)) / 10
    random_component = np.random.normal(0, 0.3, 20)
    
    
    complex_input = (sine_pattern + exponential_pattern + random_component)
    
    
    complex_input = (complex_input - complex_input.min()) / (complex_input.max() - complex_input.min())
    
    return complex_input


if __name__ == "__main__":
    print("=== 20-Qubit Quantum Pattern Recognition Solver ===\n")
    
    
    quantum_solver = QuantumPatternRecognizer(num_qubits=20)
    
    
    print("Generating complex 20-dimensional input pattern...")
    problem_input = generate_complex_problem()
    
    print(f"Input vector: {np.round(problem_input, 3)}")
    print(f"Input statistics - Mean: {np.mean(problem_input):.3f}, Std: {np.std(problem_input):.3f}")
    
    
    print("\n" + "="*50)
    results = quantum_solver.solve_pattern_problem(problem_input, shots=2048)
    
    
    print("\n=== QUANTUM SOLUTION ===")
    print(f"Most probable output state: |{results['most_probable']}⟩")
    print(f"Quantum state entropy: {results['entropy']:.3f} bits")
    print(f"Number of unique states observed: {len(results['counts'])}")
    
    
    print("\nTop 5 measurement outcomes:")
    sorted_counts = sorted(results['counts'].items(), key=lambda x: x[1], reverse=True)[:5]
    for state, count in sorted_counts:
        probability = count / 2048 * 100
        print(f"  |{state}⟩: {count} shots ({probability:.1f}%)")
    

    print("\nGenerating visualization...")
    quantum_solver.visualize_results(results)
    print(f"\nCircuit depth: {results['circuit'].depth()}")
    print(f"Total gates: {sum(results['circuit'].count_ops().values())}")
    print("Gate counts:", results['circuit'].count_ops())
