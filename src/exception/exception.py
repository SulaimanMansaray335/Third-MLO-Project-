import sys 
from src.logging import logger 

class CustomException(Exception):
    def __init__(self, error_message, error_details: sys):

        self.error_message = error_message
        _, _, tb_exc = error_details.exc_info()

        self.lineno = tb_exc.tb_lineno 
        self.filename = tb_exc.tb_frame.f_code.co_filename

        def __str__(self):
            return "Error found in python script name [{0}] line number [{1}] error message [{2}].".format(
                self.filename, self.lineno, str(self.error)
            )

