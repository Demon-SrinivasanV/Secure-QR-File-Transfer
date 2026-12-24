/*
 * Runs in the reader's page inside the app for Android. Pages in an app have no downloads,
 * so this hands a finished file over to the app piece by piece. The other half is class
 * Saver in MainActivity.java.
 */
SQ.saveFile = (file, name) => new Promise(resolve => {
  const PIECE = 3 << 20;

  const read = blob => new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.slice(reader.result.indexOf(',') + 1));
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(blob); // the app gets Base64, because only text can be handed over
  });

  // The app calls this once a place was chosen, or with false if none was.
  SQ.placeChosen = async chosen => {
    let fine = chosen;
    try {
      for (let at = 0; fine && at < file.size; at += PIECE) fine = Saver.write(await read(file.slice(at, at + PIECE)));
    } catch (error) {
      console.error(error);
      fine = false;
    }
    resolve(chosen && Saver.finish(fine));
  };

  Saver.choosePlace(name);
});
