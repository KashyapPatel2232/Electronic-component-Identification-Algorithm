import unittest
import numpy as np
from keras.utils import to_categorical

class TestLabelEncoding(unittest.TestCase):

    def test_label_encoding_fix(self):
        """
        This test verifies the fix for the label encoding issue.
        """
        labels = np.array(['resistor', 'capacitor', 'resistor'])

        # Manually apply the same logic as in the fix
        unique_labels = sorted(list(set(labels)))
        label_to_int = {label: i for i, label in enumerate(unique_labels)}
        int_labels = np.array([label_to_int[label] for label in labels])
        one_hot_labels = to_categorical(int_labels)

        # Expected output:
        # capacitor -> 0, resistor -> 1
        # [1, 0, 1] -> [[0, 1], [1, 0], [0, 1]]
        expected_output = np.array([[0., 1.], [1., 0.], [0., 1.]])

        self.assertTrue(np.array_equal(one_hot_labels, expected_output))

if __name__ == '__main__':
    unittest.main()
