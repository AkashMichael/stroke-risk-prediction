import sys
from logger import logger

def error_message_detail(error, error_detail: sys):
    """
    Builds a detailed error message including filename and line number.
    """
    _, _, exc_tb = error_detail.exc_info()
    file_name = exc_tb.tb_frame.f_code.co_filename
    line_number = exc_tb.tb_lineno
    error_message = (
        f"❌ Error occurred in Python script: {file_name}, "
        f"line {line_number} -> {str(error)}"
    )
    return error_message

class CustomException(Exception):
    def __init__(self, error_message, error_detail: sys):
        super().__init__(error_message)
        self.error_message = error_message_detail(error_message, error_detail)
        # Log automatically whenever raised
        logger.error(self.error_message)

    def __str__(self):
        return self.error_message

# ✅ Optional direct test
if __name__ == "__main__":
    try:
        x = 1 / 0  # ZeroDivisionError
    except Exception as e:
        raise CustomException(e, sys)
