from modelos.mejorador_ia import MejoradorSwin2SR
from modelos.descripcion_vision import DescriptorBLIP
from ui.portarretrato import PortarretratoDigital


if __name__ == "__main__":
    mejorador = MejoradorSwin2SR()
    descriptor = DescriptorBLIP()
    marco = PortarretratoDigital(mejorador, descriptor)
    marco.ejecutar()