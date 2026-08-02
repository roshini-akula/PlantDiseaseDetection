const fileInput = document.getElementById("file");
const preview = document.getElementById("preview");

fileInput.addEventListener("change", function () {

    const file = this.files[0];

    if(file){

        const reader = new FileReader();

        preview.style.display = "block";

        reader.addEventListener("load", function(){

            preview.setAttribute("src", this.result);

        });

        reader.readAsDataURL(file);

    }

});